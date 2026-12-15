use nanocode_http::types::header::HeaderMap;
use nanocode_types::events::{RateLimitBucket, RateLimitObserved};
use serde_json::Value;

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn header_f64(headers: &HeaderMap, name: &str) -> Option<f64> {
    header_str(headers, name)?
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

fn header_u64(headers: &HeaderMap, name: &str) -> Option<u64> {
    header_str(headers, name)?.parse::<u64>().ok()
}

fn status_for_used_percent(used_percent: f64, rejected: bool) -> String {
    if rejected || used_percent >= 100.0 {
        "rejected".to_owned()
    } else if used_percent >= 80.0 {
        "allowed_warning".to_owned()
    } else {
        "allowed".to_owned()
    }
}

fn bucket_id_for_window(prefix: &str, window_minutes: Option<u64>) -> String {
    match window_minutes {
        Some(minutes) if minutes >= 7 * 24 * 60 - 60 => "codex-weekly".to_owned(),
        Some(minutes) if (240..=360).contains(&minutes) => "codex-5h".to_owned(),
        _ => match prefix {
            "primary" => "codex-5h".to_owned(),
            "secondary" => "codex-weekly".to_owned(),
            other => format!("codex-{other}"),
        },
    }
}

fn parse_header_window(
    headers: &HeaderMap,
    prefix: &str,
    now_secs: u64,
    rejected: bool,
) -> Option<RateLimitBucket> {
    let used = header_f64(headers, &format!("x-codex-{prefix}-used-percent"));
    let window_minutes = header_u64(headers, &format!("x-codex-{prefix}-window-minutes"));
    let reset_at = header_u64(headers, &format!("x-codex-{prefix}-reset-at")).or_else(|| {
        header_u64(headers, &format!("x-codex-{prefix}-reset-after-seconds"))
            .map(|after| now_secs.saturating_add(after))
    });

    if used.is_none() && reset_at.is_none() {
        return None;
    }

    let remaining_fraction = used.map(|percent| (1.0 - percent / 100.0).clamp(0.0, 1.0));
    let status = used
        .map(|percent| status_for_used_percent(percent, rejected))
        .or_else(|| rejected.then(|| "rejected".to_owned()));

    Some(RateLimitBucket {
        bucket_id: bucket_id_for_window(prefix, window_minutes),
        remaining_fraction,
        resets_at: reset_at,
        status,
        model_group: None,
    })
}

pub fn parse_codex_rate_limit_headers(
    headers: &HeaderMap,
    rejected: bool,
) -> Option<RateLimitObserved> {
    let now_secs = nanocode_platform::unix_millis() / 1000;
    parse_codex_rate_limit_headers_at(headers, now_secs, rejected)
}

pub fn parse_codex_rate_limit_headers_at(
    headers: &HeaderMap,
    now_secs: u64,
    rejected: bool,
) -> Option<RateLimitObserved> {
    let mut buckets = Vec::new();
    if let Some(bucket) = parse_header_window(headers, "primary", now_secs, rejected) {
        buckets.push(bucket);
    }
    if let Some(bucket) = parse_header_window(headers, "secondary", now_secs, rejected) {
        buckets.push(bucket);
    }
    if buckets.is_empty() {
        return None;
    }
    let status = if rejected
        || buckets
            .iter()
            .any(|bucket| bucket.status.as_deref() == Some("rejected"))
    {
        Some("rejected".to_owned())
    } else if buckets
        .iter()
        .any(|bucket| bucket.status.as_deref() == Some("allowed_warning"))
    {
        Some("allowed_warning".to_owned())
    } else {
        Some("allowed".to_owned())
    };
    Some(RateLimitObserved {
        provider: "codex".to_owned(),
        account: None,
        status,
        representative_claim: None,
        fallback: None,
        buckets,
    })
}

fn parse_json_window(window: &Value, prefix: &str, now_secs: u64) -> Option<RateLimitBucket> {
    let object = window.as_object()?;
    let used = object
        .get("used_percent")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite());
    let window_minutes = object
        .get("window_minutes")
        .and_then(Value::as_u64)
        .or_else(|| {
            object
                .get("limit_window_seconds")
                .and_then(Value::as_u64)
                .map(|seconds| seconds / 60)
        });
    let resets_at = object
        .get("resets_at")
        .or_else(|| object.get("reset_at"))
        .and_then(Value::as_u64)
        .or_else(|| {
            object
                .get("resets_in_seconds")
                .or_else(|| object.get("reset_after_seconds"))
                .and_then(Value::as_u64)
                .map(|after| now_secs.saturating_add(after))
        });

    if used.is_none() && resets_at.is_none() {
        return None;
    }

    let remaining_fraction = used.map(|percent| (1.0 - percent / 100.0).clamp(0.0, 1.0));
    let status = used.map(|percent| status_for_used_percent(percent, false));

    Some(RateLimitBucket {
        bucket_id: bucket_id_for_window(prefix, window_minutes),
        remaining_fraction,
        resets_at,
        status,
        model_group: None,
    })
}

pub fn parse_codex_rate_limit_event(raw: &str) -> Option<RateLimitObserved> {
    let now_secs = nanocode_platform::unix_millis() / 1000;
    parse_codex_rate_limit_event_at(raw, now_secs)
}

pub fn parse_codex_rate_limit_event_at(raw: &str, now_secs: u64) -> Option<RateLimitObserved> {
    let value: Value = serde_json::from_str(raw).ok()?;
    let rate_limits = value
        .get("rate_limits")
        .or_else(|| value.pointer("/response/rate_limits"))
        .or_else(|| value.pointer("/info/rate_limits"))?;

    let mut buckets = Vec::new();
    if let Some(primary) = rate_limits
        .get("primary")
        .or_else(|| rate_limits.get("primary_window"))
        && let Some(bucket) = parse_json_window(primary, "primary", now_secs)
    {
        buckets.push(bucket);
    }
    if let Some(secondary) = rate_limits
        .get("secondary")
        .or_else(|| rate_limits.get("secondary_window"))
        && let Some(bucket) = parse_json_window(secondary, "secondary", now_secs)
    {
        buckets.push(bucket);
    }
    if buckets.is_empty() {
        return None;
    }
    let status = if buckets
        .iter()
        .any(|bucket| bucket.status.as_deref() == Some("rejected"))
    {
        Some("rejected".to_owned())
    } else if buckets
        .iter()
        .any(|bucket| bucket.status.as_deref() == Some("allowed_warning"))
    {
        Some("allowed_warning".to_owned())
    } else {
        Some("allowed".to_owned())
    };
    Some(RateLimitObserved {
        provider: "codex".to_owned(),
        account: None,
        status,
        representative_claim: None,
        fallback: None,
        buckets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nanocode_http::types::header::{HeaderName, HeaderValue};

    #[test]
    fn parses_codex_rate_limit_headers() {
        let mut headers = HeaderMap::new();
        for (name, value) in [
            ("x-codex-primary-used-percent", "35"),
            ("x-codex-primary-window-minutes", "300"),
            ("x-codex-primary-reset-after-seconds", "1800"),
            ("x-codex-secondary-used-percent", "85.5"),
            ("x-codex-secondary-window-minutes", "10080"),
            ("x-codex-secondary-reset-at", "1766500000"),
        ] {
            headers.insert(
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        let observed = parse_codex_rate_limit_headers_at(&headers, 1765800000, false).unwrap();
        assert_eq!(observed.provider, "codex");
        assert_eq!(observed.status.as_deref(), Some("allowed_warning"));
        assert_eq!(observed.buckets.len(), 2);
        assert_eq!(observed.buckets[0].bucket_id, "codex-5h");
        assert!((observed.buckets[0].remaining_fraction.unwrap() - 0.65).abs() < 1e-9);
        assert_eq!(observed.buckets[0].resets_at, Some(1765801800));
        assert_eq!(observed.buckets[0].status.as_deref(), Some("allowed"));
        assert_eq!(observed.buckets[1].bucket_id, "codex-weekly");
        assert!((observed.buckets[1].remaining_fraction.unwrap() - 0.145).abs() < 1e-9);
        assert_eq!(observed.buckets[1].resets_at, Some(1766500000));
        assert_eq!(
            observed.buckets[1].status.as_deref(),
            Some("allowed_warning")
        );
    }

    #[test]
    fn parses_codex_rate_limits_from_sse_payload() {
        let raw = r#"{"type":"codex.rate_limits","rate_limits":{"primary":{"used_percent":100.0,"window_minutes":300,"resets_at":1765840000},"secondary":{"used_percent":40.0,"window_minutes":10080,"resets_in_seconds":3600}}}"#;
        let observed = parse_codex_rate_limit_event_at(raw, 1765800000).unwrap();
        assert_eq!(observed.status.as_deref(), Some("rejected"));
        assert_eq!(observed.buckets[0].bucket_id, "codex-5h");
        assert_eq!(observed.buckets[0].remaining_fraction, Some(0.0));
        assert_eq!(observed.buckets[0].resets_at, Some(1765840000));
        assert_eq!(observed.buckets[0].status.as_deref(), Some("rejected"));
        assert_eq!(observed.buckets[1].bucket_id, "codex-weekly");
        assert!((observed.buckets[1].remaining_fraction.unwrap() - 0.60).abs() < 1e-9);
        assert_eq!(observed.buckets[1].resets_at, Some(1765803600));
    }
}
