use nanocode_http::types::header::{HeaderMap, header_f64, header_str, header_u64};
use nanocode_types_core::events::{RateLimitBucket, RateLimitObserved};

const WINDOWS: [(&str, &str, Option<&str>); 4] = [
    ("5h", "five_hour", None),
    ("7d", "seven_day", None),
    ("7d_sonnet", "seven_day_sonnet", Some("sonnet")),
    ("7d_oi", "seven_day_overage_included", None),
];

fn parse_window_bucket(
    headers: &HeaderMap,
    prefix: &str,
    bucket_id: &str,
    model_group: Option<&str>,
) -> Option<RateLimitBucket> {
    let util_header = format!("anthropic-ratelimit-unified-{prefix}-utilization");
    let reset_header = format!("anthropic-ratelimit-unified-{prefix}-reset");
    let status_header = format!("anthropic-ratelimit-unified-{prefix}-status");

    let utilization = header_f64(headers, &util_header).filter(|used| *used >= 0.0);
    let resets_at = header_u64(headers, &reset_header);
    let status = header_str(headers, &status_header).map(str::to_ascii_lowercase);

    if utilization.is_none() && resets_at.is_none() && status.is_none() {
        return None;
    }

    let remaining_fraction = utilization.map(|used| (1.0 - used).clamp(0.0, 1.0));
    Some(RateLimitBucket {
        bucket_id: bucket_id.to_owned(),
        remaining_fraction,
        resets_at,
        status,
        model_group: model_group.map(str::to_owned),
    })
}

pub fn parse_unified_rate_limit(
    headers: &HeaderMap,
    account: Option<&str>,
) -> Option<RateLimitObserved> {
    let top_status =
        header_str(headers, "anthropic-ratelimit-unified-status").map(str::to_ascii_lowercase);
    let representative_claim =
        header_str(headers, "anthropic-ratelimit-unified-representative-claim").map(|claim| {
            WINDOWS
                .iter()
                .find_map(|(prefix, bucket_id, _)| (*prefix == claim).then_some(*bucket_id))
                .unwrap_or(claim)
        });
    let top_reset = header_u64(headers, "anthropic-ratelimit-unified-reset");

    let mut buckets: Vec<_> = WINDOWS
        .iter()
        .filter_map(|(prefix, bucket_id, model_group)| {
            parse_window_bucket(headers, prefix, bucket_id, *model_group)
        })
        .collect();

    let claimed = representative_claim.or_else(|| buckets.is_empty().then_some("unified"));
    if let Some(reset) = top_reset
        && let Some(claimed) = claimed
    {
        if let Some(bucket) = buckets
            .iter_mut()
            .find(|bucket| bucket.bucket_id == claimed)
        {
            bucket.resets_at.get_or_insert(reset);
            if bucket.status.is_none() {
                bucket.status.clone_from(&top_status);
            }
        } else {
            buckets.push(RateLimitBucket {
                bucket_id: claimed.to_owned(),
                remaining_fraction: None,
                resets_at: Some(reset),
                status: top_status.clone(),
                model_group: None,
            });
        }
    }

    if buckets.is_empty() && top_status.is_none() && representative_claim.is_none() {
        return None;
    }

    Some(RateLimitObserved {
        provider: "claude".to_owned(),
        account: account.map(str::to_owned),
        status: top_status,
        representative_claim: representative_claim.map(str::to_owned),
        buckets,
    })
}

pub fn unified_reset_unix_secs(headers: &HeaderMap) -> Option<u64> {
    if let Some(reset) = header_u64(headers, "anthropic-ratelimit-unified-reset") {
        return Some(reset);
    }
    if let Some(observed) = parse_unified_rate_limit(headers, None)
        && let Some(reset) = observed.rejected_reset()
    {
        return Some(reset);
    }
    crate::retry_after(headers).map(|delay| {
        nanocode_platform::unix_millis()
            .saturating_div(1000)
            .saturating_add(delay.as_secs())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nanocode_http::types::header::{HeaderName, HeaderValue};

    fn headers_from(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(
                HeaderName::from_bytes(name.as_bytes()).expect("valid header name"),
                HeaderValue::from_str(value).expect("valid header value"),
            );
        }
        map
    }

    #[test]
    fn parses_anthropic_unified_headers_into_normalized_buckets() {
        let headers = headers_from(&[
            ("anthropic-ratelimit-unified-status", "allowed_warning"),
            (
                "anthropic-ratelimit-unified-representative-claim",
                "five_hour",
            ),
            ("anthropic-ratelimit-unified-5h-utilization", "0.75"),
            ("anthropic-ratelimit-unified-5h-reset", "1765840000"),
            ("anthropic-ratelimit-unified-5h-status", "allowed_warning"),
            ("anthropic-ratelimit-unified-7d-utilization", "0.20"),
            ("anthropic-ratelimit-unified-7d-reset", "1766400000"),
            ("anthropic-ratelimit-unified-7d-status", "allowed"),
            ("anthropic-ratelimit-unified-7d_sonnet-utilization", "0.10"),
            ("anthropic-ratelimit-unified-7d_sonnet-reset", "1766400000"),
            ("anthropic-ratelimit-unified-7d_sonnet-status", "allowed"),
            ("anthropic-ratelimit-unified-7d_oi-utilization", "0.05"),
            ("anthropic-ratelimit-unified-7d_oi-reset", "1766500000"),
            ("anthropic-ratelimit-unified-7d_oi-status", "allowed"),
            ("anthropic-ratelimit-unified-overage-utilization", "1.0"),
            ("anthropic-ratelimit-unified-overage-reset", "1767200000"),
            ("anthropic-ratelimit-unified-overage-status", "rejected"),
        ]);

        let observed = parse_unified_rate_limit(&headers, Some("work")).expect("observed");
        assert_eq!(observed.provider, "claude");
        assert_eq!(observed.account.as_deref(), Some("work"));
        assert_eq!(observed.status.as_deref(), Some("allowed_warning"));
        assert_eq!(observed.representative_claim.as_deref(), Some("five_hour"));
        assert_eq!(observed.buckets.len(), 4);

        assert_eq!(observed.buckets[0].bucket_id, "five_hour");
        assert!((observed.buckets[0].remaining_fraction.unwrap() - 0.25).abs() < 1e-9);
        assert_eq!(observed.buckets[0].resets_at, Some(1765840000));
        assert_eq!(
            observed.buckets[0].status.as_deref(),
            Some("allowed_warning")
        );

        assert_eq!(observed.buckets[1].bucket_id, "seven_day");
        assert!((observed.buckets[1].remaining_fraction.unwrap() - 0.80).abs() < 1e-9);
        assert_eq!(observed.buckets[1].resets_at, Some(1766400000));
        assert_eq!(observed.buckets[1].status.as_deref(), Some("allowed"));

        assert_eq!(observed.buckets[2].bucket_id, "seven_day_sonnet");
        assert_eq!(observed.buckets[2].model_group.as_deref(), Some("sonnet"));
        assert!((observed.buckets[2].remaining_fraction.unwrap() - 0.90).abs() < 1e-9);

        assert_eq!(observed.buckets[3].bucket_id, "seven_day_overage_included");
        assert!((observed.buckets[3].remaining_fraction.unwrap() - 0.95).abs() < 1e-9);
        assert_eq!(observed.buckets[3].resets_at, Some(1766500000));
        assert_eq!(observed.buckets[3].status.as_deref(), Some("allowed"));
    }

    #[test]
    fn claimed_fable_window_takes_the_top_level_status_not_the_overage_status() {
        for status in ["allowed_warning", "rejected"] {
            let headers = headers_from(&[
                ("anthropic-ratelimit-unified-status", status),
                (
                    "anthropic-ratelimit-unified-representative-claim",
                    "seven_day_overage_included",
                ),
                ("anthropic-ratelimit-unified-reset", "1798635600"),
                ("anthropic-ratelimit-unified-5h-utilization", "0.21"),
                ("anthropic-ratelimit-unified-7d-utilization", "0.41"),
                ("anthropic-ratelimit-unified-overage-status", "rejected"),
            ]);
            let observed = parse_unified_rate_limit(&headers, None).expect("observed");
            assert_eq!(observed.buckets.len(), 3);
            assert_eq!(observed.buckets[0].resets_at, None);
            assert_eq!(observed.buckets[1].resets_at, None);
            assert_eq!(
                observed.buckets[2],
                RateLimitBucket {
                    bucket_id: "seven_day_overage_included".to_owned(),
                    remaining_fraction: None,
                    resets_at: Some(1798635600),
                    status: Some(status.to_owned()),
                    model_group: None,
                }
            );
            assert_eq!(
                observed.rejected_reset(),
                (status == "rejected").then_some(1798635600)
            );
        }
    }

    #[test]
    fn overage_never_becomes_the_fable_window() {
        let overage = [
            ("anthropic-ratelimit-unified-overage-status", "rejected"),
            ("anthropic-ratelimit-unified-overage-reset", "1767200000"),
            ("anthropic-ratelimit-unified-7d_overage-status", "rejected"),
        ];
        let observed = parse_unified_rate_limit(
            &headers_from(&[("anthropic-ratelimit-unified-status", "allowed")]),
            None,
        );
        let mut with_overage = overage.to_vec();
        with_overage.push(("anthropic-ratelimit-unified-status", "allowed"));
        assert_eq!(
            parse_unified_rate_limit(&headers_from(&with_overage), None),
            observed
        );

        let mut claimed = overage.to_vec();
        claimed.extend([
            ("anthropic-ratelimit-unified-status", "rejected"),
            (
                "anthropic-ratelimit-unified-representative-claim",
                "overage",
            ),
            ("anthropic-ratelimit-unified-reset", "1767200000"),
            ("anthropic-ratelimit-unified-5h-status", "allowed"),
        ]);
        let observed = parse_unified_rate_limit(&headers_from(&claimed), None).expect("observed");
        let ids = observed
            .buckets
            .iter()
            .map(|bucket| bucket.bucket_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, ["five_hour", "overage"]);
    }

    #[test]
    fn malformed_fable_headers_stay_absent() {
        for used in ["-0.5", "NaN", "inf", "soon"] {
            let headers = headers_from(&[
                ("anthropic-ratelimit-unified-7d_oi-utilization", used),
                ("anthropic-ratelimit-unified-7d_oi-reset", "soon"),
            ]);
            assert_eq!(parse_unified_rate_limit(&headers, None), None);
        }
    }

    #[test]
    fn normalizes_short_representative_claims_only_when_header_is_present() {
        for (raw, expected) in [
            ("5h", "five_hour"),
            ("7d", "seven_day"),
            ("7d_sonnet", "seven_day_sonnet"),
            ("7d_oi", "seven_day_overage_included"),
            ("five_hour", "five_hour"),
            ("custom_window", "custom_window"),
        ] {
            let headers = headers_from(&[
                ("anthropic-ratelimit-unified-representative-claim", raw),
                ("anthropic-ratelimit-unified-reset", "1766500000"),
            ]);
            let observed = parse_unified_rate_limit(&headers, None).expect("observed");
            assert_eq!(observed.representative_claim.as_deref(), Some(expected));
            assert_eq!(observed.buckets.len(), 1);
            assert_eq!(observed.buckets[0].bucket_id, expected);
        }

        let absent = headers_from(&[
            ("anthropic-ratelimit-unified-status", "rejected"),
            ("anthropic-ratelimit-unified-reset", "1766500000"),
        ]);
        let observed = parse_unified_rate_limit(&absent, None).expect("observed");
        assert_eq!(observed.representative_claim, None);
        assert_eq!(observed.buckets[0].bucket_id, "unified");
    }

    #[test]
    fn returns_none_when_no_unified_headers_present() {
        let headers = headers_from(&[("content-type", "text/event-stream")]);
        assert!(parse_unified_rate_limit(&headers, None).is_none());
    }

    #[test]
    fn extracts_reset_unix_secs_from_429_headers() {
        let headers = headers_from(&[
            ("anthropic-ratelimit-unified-status", "rejected"),
            ("anthropic-ratelimit-unified-5h-utilization", "1.0"),
            ("anthropic-ratelimit-unified-5h-reset", "1765855555"),
            ("anthropic-ratelimit-unified-5h-status", "rejected"),
        ]);
        assert_eq!(unified_reset_unix_secs(&headers), Some(1765855555));
    }

    #[test]
    fn claude_1h_cache_ttl_serializes_ephemeral_1h_on_request_system_and_tools() {
        use crate::{
            CacheControl, CacheTtl, CacheType, ClaudeToolSpec, MessagesRequest, ToolDefinition,
        };
        use serde_json::json;
        use std::sync::Arc;

        let mut request = MessagesRequest {
            model: "claude-sonnet-4-6".to_owned(),
            max_tokens: 1024,
            cache_control: Some(CacheControl {
                kind: CacheType::Ephemeral,
                ttl: Some(CacheTtl::OneHour),
            }),
            output_config: None,
            speed: None,
            tool_choice: None,
            thinking: None,
            context_management: None,
            compaction: None,
            diagnostics: None,
            system: Some(Arc::new(json!([
                {
                    "type": "text",
                    "text": "You are a helpful assistant.",
                    "cache_control": { "type": "ephemeral" }
                }
            ]))),
            messages: Vec::new(),
            container: None,
            tools: vec![ClaudeToolSpec::Client(ToolDefinition {
                name: "Bash".to_owned(),
                description: Arc::from("Run shell"),
                input_schema: json!({"type": "object"}).into(),
                cache_control: Some(CacheControl::ephemeral()),
                strict: None,
                defer_loading: false,
            })],
            effort_updates: false,
        };
        request.apply_cache_ttl();
        let encoded = serde_json::to_value(&request).expect("serialize request");
        assert_eq!(encoded["cache_control"]["type"], "ephemeral");
        assert_eq!(encoded["cache_control"]["ttl"], "1h");
        assert_eq!(encoded["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(encoded["system"][0]["cache_control"]["ttl"], "1h");
        assert_eq!(encoded["tools"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(encoded["tools"][0]["cache_control"]["ttl"], "1h");
    }
}
