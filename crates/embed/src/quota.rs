use std::path::Path;

use nanocode::antigravity::{Client, SubscriptionStore, antigravity_account_file_in};
use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use crate::host::Result;

const CLAUDE_USAGE_URL: &str = "https://api.anthropic.com/api/oauth/usage";
const CODEX_USAGE_URL: &str = "https://chatgpt.com/backend-api/wham/usage";
const QUOTA_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum QuotaHarness {
    Antigravity,
    Claude,
    Codex,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuotaBucket {
    pub bucket_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remaining_fraction: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resets_at: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_group: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuotaReport {
    pub provider: String,
    pub account: String,
    pub buckets: Vec<QuotaBucket>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClaudeQuotaEvidence {
    pub report: QuotaReport,
    pub five_hour_explicit_zero_null_reset: bool,
    pub five_hour_dated_valid: bool,
    pub seven_day_valid: bool,
}

pub async fn run(
    harness: QuotaHarness,
    account: Option<&str>,
    home: &Path,
    json: bool,
) -> Result<()> {
    let report = fetch(harness, account, home).await?;
    let mut out = std::io::stdout().lock();
    if json {
        serde_json::to_writer(&mut out, &report)?;
        std::io::Write::write_all(&mut out, b"\n")?;
    } else {
        use std::io::Write as _;
        writeln!(out, "provider: {}", report.provider)?;
        writeln!(out, "account: {}", report.account)?;
        for bucket in &report.buckets {
            let pct = bucket
                .remaining_fraction
                .map_or_else(|| "n/a".to_owned(), |f| format!("{:.1}%", f * 100.0));
            let status = bucket.status.as_deref().unwrap_or("unknown");
            let reset = bucket
                .resets_at
                .map_or_else(|| "n/a".to_owned(), |ts| ts.to_string());
            writeln!(
                out,
                "  {}: remaining={pct} status={status} resets_at={reset}",
                bucket.bucket_id
            )?;
        }
    }
    std::io::Write::flush(&mut out)?;
    Ok(())
}

pub(crate) fn account_label(account: Option<&str>) -> &str {
    account
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("default")
}

pub async fn fetch(
    harness: QuotaHarness,
    account: Option<&str>,
    home: &Path,
) -> Result<QuotaReport> {
    let account_label = account_label(account);
    let account = Some(account_label);
    match harness {
        QuotaHarness::Antigravity => {
            let path = antigravity_account_file_in(home, account)?;
            if !path.is_file() {
                return Err(format!(
                    "Antigravity account {account_label:?} is not signed in at {}; run `nc login antigravity{}`",
                    path.display(),
                    if account_label == "default" {
                        String::new()
                    } else {
                        format!(" --account {account_label}")
                    }
                )
                .into());
            }
            let sender =
                Client::native_sender().map_err(|_| "Antigravity quota client unavailable")?;
            let auth = SubscriptionStore::new(path)
                .load_auth(sender)
                .await
                .map_err(|_| "Antigravity quota auth failed")?;
            let payload = auth
                .available_models()
                .await
                .map_err(|_| "Antigravity quota request failed")?;
            Ok(parse_antigravity_quota(&payload, account_label))
        }
        QuotaHarness::Claude => Ok(fetch_claude_quota(account_label, home).await?.report),
        QuotaHarness::Codex => {
            let auth = nanocode::codex::auth::load_chatgpt_home_account_from(home, account)
                .map_err(|_| "Codex quota account is not signed in")?;
            let snapshot = auth
                .snapshot()
                .await
                .map_err(|_| "Codex quota auth failed")?;
            nanocode::codex::transport::install_default_rustls_crypto_provider();
            let mut request = nanocode_http::client()
                .get(CODEX_USAGE_URL)
                .timeout(QUOTA_TIMEOUT)
                .bearer_auth(snapshot.bearer())
                .header(
                    nanocode_http::header::USER_AGENT,
                    concat!("nanocode/", env!("CARGO_PKG_VERSION")),
                );
            if let Some(account_id) = snapshot.account_id() {
                request = request.header("ChatGPT-Account-ID", account_id);
            }
            let response = request
                .send()
                .await
                .map(nanocode_http::decode_flate_response)
                .map_err(|_| "Codex quota request failed")?;
            let body = usage_body("Codex", response).await?;
            let payload = usage_json("Codex", &body)?;
            let now_secs = nanocode_platform::unix_millis() / 1000;
            Ok(parse_codex_usage_quota(&payload, account_label, now_secs))
        }
    }
}

pub async fn fetch_claude_with_evidence(
    account: Option<&str>,
    home: &Path,
) -> Result<ClaudeQuotaEvidence> {
    fetch_claude_quota(account_label(account), home).await
}

async fn fetch_claude_quota(account: &str, home: &Path) -> Result<ClaudeQuotaEvidence> {
    let token = nanocode::claude::claude_home_access_token_at(home, Some(account))
        .await
        .map_err(|_| "Claude quota auth failed")?;
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    let response = nanocode_http::client()
        .get(CLAUDE_USAGE_URL)
        .timeout(QUOTA_TIMEOUT)
        .bearer_auth(token)
        .header("anthropic-beta", "oauth-2025-04-20")
        .header(
            nanocode_http::header::USER_AGENT,
            concat!("nanocode/", env!("CARGO_PKG_VERSION")),
        )
        .send()
        .await
        .map(nanocode_http::decode_flate_response)
        .map_err(|_| "Claude quota request failed")?;
    let body = usage_body("Claude", response).await?;
    parse_claude_usage_quota_with_evidence(&body, account)
}

async fn usage_body(provider: &str, response: nanocode_http::Response) -> Result<String> {
    let status = response.status();
    if !status.is_success() {
        return Err(format!(
            "{provider} quota endpoint returned HTTP {}",
            status.as_u16()
        )
        .into());
    }
    response
        .text()
        .await
        .map_err(|_| format!("{provider} quota response read failed").into())
}

fn usage_json(provider: &str, body: &str) -> Result<Value> {
    serde_json::from_str(body).map_err(|_| format!("{provider} quota JSON decode failed").into())
}

fn status_from_remaining(remaining: Option<f64>) -> Option<String> {
    let remaining = remaining?;
    if remaining <= 0.0 {
        Some("rejected".to_owned())
    } else if remaining < 0.2 {
        Some("allowed_warning".to_owned())
    } else {
        Some("allowed".to_owned())
    }
}

fn infer_antigravity_model_group(model_id: &str, entry: &Value) -> Option<String> {
    for key in ["quotaGroup", "modelGroup", "quota_group", "model_group"] {
        if let Some(group) = entry
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            return Some(group.to_owned());
        }
    }
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("claude") {
        Some("claude".to_owned())
    } else if lower.contains("flash") {
        Some("gemini-flash".to_owned())
    } else if lower.contains("gemini") {
        Some("gemini-pro".to_owned())
    } else if lower.contains("gpt") || lower.contains("o3") || lower.contains("o4") {
        Some("openai".to_owned())
    } else {
        None
    }
}

fn parse_timestamp(value: &Value) -> Option<u64> {
    if let Some(secs) = value.as_u64() {
        return Some(secs);
    }
    if let Some(text) = value.as_str() {
        if let Ok(secs) = text.trim().parse::<u64>() {
            return Some(secs);
        }
        return parse_rfc3339_unix_secs(text.trim());
    }
    None
}

pub fn parse_rfc3339_unix_secs(input: &str) -> Option<u64> {
    rfc3339_unix_secs(input, false)
}

fn rfc3339_unix_secs(input: &str, strict: bool) -> Option<u64> {
    fn component<T: std::str::FromStr>(text: &str, strict: bool) -> Option<T> {
        if strict && !text.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        text.parse().ok()
    }

    let bytes = input.as_bytes();
    if bytes.len() < 20 {
        return None;
    }
    if bytes[4] != b'-' || bytes[7] != b'-' || !matches!(bytes[10], b'T' | b't' | b' ') {
        return None;
    }
    if bytes[13] != b':' || bytes[16] != b':' {
        return None;
    }
    let year: i64 = component(input.get(0..4)?, strict)?;
    let month: u32 = component(input.get(5..7)?, strict)?;
    let day: u32 = component(input.get(8..10)?, strict)?;
    let hour: u32 = component(input.get(11..13)?, strict)?;
    let minute: u32 = component(input.get(14..16)?, strict)?;
    let second: u32 = component(input.get(17..19)?, strict)?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    let mut rest = input.get(19..)?;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if strict && frac_len == 0 {
            return None;
        }
        rest = after_dot.get(frac_len..)?;
    }
    let offset_secs: i64 = if rest.eq_ignore_ascii_case("Z") {
        0
    } else if rest.len() == 6
        && matches!(rest.as_bytes()[0], b'+' | b'-')
        && rest.as_bytes()[3] == b':'
    {
        let sign: i64 = if rest.as_bytes()[0] == b'+' { 1 } else { -1 };
        let off_h: i64 = component(rest.get(1..3)?, strict)?;
        let off_m: i64 = component(rest.get(4..6)?, strict)?;
        if off_h > 23 || off_m > 59 {
            return None;
        }
        sign * (off_h * 3600 + off_m * 60)
    } else {
        return None;
    };

    let days_since_epoch = nanocode_platform::days_from_civil(year, month.into(), day.into());
    if strict
        && (bytes[10] == b' '
            || second == 60
            || rest == "-00:00"
            || nanocode_platform::civil_from_days(days_since_epoch)
                != (year, month.into(), day.into()))
    {
        return None;
    }

    let secs = days_since_epoch * 86_400
        + i64::from(hour) * 3600
        + i64::from(minute) * 60
        + i64::from(second)
        - offset_secs;
    u64::try_from(secs).ok()
}

pub fn parse_antigravity_quota(payload: &Value, account: &str) -> QuotaReport {
    let mut buckets = Vec::new();

    let mut parse_entry = |model_id: &str, entry: &Value| {
        let Some(quota) = entry.get("quotaInfo").or_else(|| entry.get("quota_info")) else {
            return;
        };
        let remaining_fraction = quota
            .get("remainingFraction")
            .or_else(|| quota.get("remaining_fraction"))
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite())
            .map(|value| value.clamp(0.0, 1.0));
        let resets_at = quota
            .get("resetTime")
            .or_else(|| quota.get("reset_time"))
            .and_then(parse_timestamp);
        if remaining_fraction.is_none() && resets_at.is_none() {
            return;
        }
        let bucket_id = entry
            .get("quotaBucket")
            .or_else(|| entry.get("bucketId"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(model_id)
            .to_owned();
        let status = quota
            .get("status")
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase)
            .or_else(|| status_from_remaining(remaining_fraction));
        let model_group = infer_antigravity_model_group(model_id, entry);
        buckets.push(QuotaBucket {
            bucket_id,
            remaining_fraction,
            resets_at,
            status,
            model_group,
        });
    };

    if let Some(models) = payload.get("models") {
        if let Some(map) = models.as_object() {
            for (model_id, entry) in map {
                parse_entry(model_id, entry);
            }
        } else if let Some(list) = models.as_array() {
            for entry in list {
                let model_id = entry
                    .get("model")
                    .or_else(|| entry.get("id"))
                    .or_else(|| entry.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                parse_entry(model_id, entry);
            }
        }
    }

    buckets.sort_by(|a, b| a.bucket_id.cmp(&b.bucket_id));
    QuotaReport {
        provider: "antigravity".to_owned(),
        account: account.to_owned(),
        buckets,
    }
}

fn valid_claude_utilization(raw: &str, used: f64) -> bool {
    if raw.starts_with('-') || !(0.0..=100.0).contains(&used) {
        return false;
    }
    let (mantissa, exponent) = raw.split_once(['e', 'E']).unwrap_or((raw, "0"));
    let Ok(exponent) = exponent.parse::<i64>() else {
        return false;
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut nonzero = whole
        .bytes()
        .chain(fraction.bytes())
        .enumerate()
        .filter(|(_, b)| *b != b'0');
    let Some((leading_zeros, first)) = nonzero.next() else {
        return true;
    };
    let integer_digits = whole.len() as i128 - leading_zeros as i128 + i128::from(exponent);
    used.is_normal()
        && (integer_digits < 3
            || (integer_digits == 3 && first == b'1' && nonzero.next().is_none()))
}

fn valid_claude_reset(value: &Value) -> bool {
    if let Some(text) = value.as_str()
        && !text.bytes().all(|b| b.is_ascii_digit())
    {
        return rfc3339_unix_secs(text, true).is_some();
    }
    let first_five_digit_year = nanocode_platform::days_from_civil(10_000, 1, 1) * 86_400;
    parse_timestamp(value).is_some_and(|secs| i128::from(secs) < i128::from(first_five_digit_year))
}

pub fn parse_claude_usage_quota_with_evidence(
    body: &str,
    account: &str,
) -> Result<ClaudeQuotaEvidence> {
    #[derive(Deserialize)]
    struct Usage<'a> {
        #[serde(borrow)]
        five_hour: Window<'a>,
    }

    #[derive(Deserialize)]
    struct WeeklyUsage<'a> {
        #[serde(borrow)]
        seven_day: Window<'a>,
    }

    #[derive(Deserialize)]
    struct Window<'a> {
        #[serde(borrow)]
        utilization: &'a RawValue,
        #[serde(borrow)]
        resets_at: &'a RawValue,
    }

    fn dated_valid(value: &Value, window: &Window<'_>) -> bool {
        let Some(used) = value.get("utilization").and_then(Value::as_f64) else {
            return false;
        };
        value.get("resets_at").is_some_and(valid_claude_reset)
            && valid_claude_utilization(window.utilization.get(), used)
    }

    let payload = usage_json("Claude", body)?;
    let five_hour = serde_json::from_str::<Usage>(body);
    let five_hour_explicit_zero_null_reset = payload.get("five_hour").is_some_and(Value::is_object)
        && five_hour.as_ref().is_ok_and(|usage| {
            let window = &usage.five_hour;
            let number = window.utilization.get();
            let significand = number.split_once(['e', 'E']).map_or(number, |(s, _)| s);
            window.resets_at.get() == "null"
                && significand.bytes().all(|byte| matches!(byte, b'0' | b'.'))
        });
    let five_hour_dated_valid = payload
        .get("five_hour")
        .is_some_and(|value| five_hour.is_ok_and(|usage| dated_valid(value, &usage.five_hour)));
    let seven_day_valid = payload.get("seven_day").is_some_and(|value| {
        serde_json::from_str::<WeeklyUsage>(body)
            .is_ok_and(|usage| dated_valid(value, &usage.seven_day))
    });
    Ok(ClaudeQuotaEvidence {
        report: parse_claude_usage_quota(&payload, account),
        five_hour_explicit_zero_null_reset,
        five_hour_dated_valid,
        seven_day_valid,
    })
}

fn is_fable_window(row: &Value) -> bool {
    row.get("kind").and_then(Value::as_str) == Some("weekly_scoped")
        && row
            .pointer("/scope/model/display_name")
            .and_then(Value::as_str)
            .and_then(|name| name.split(|c: char| !c.is_ascii_alphanumeric()).next())
            .is_some_and(|word| word.eq_ignore_ascii_case("fable"))
}

pub fn parse_claude_usage_quota(payload: &Value, account: &str) -> QuotaReport {
    let mut buckets = Vec::new();
    let windows = [
        ("five_hour", "five_hour", None),
        ("seven_day", "seven_day", None),
        ("seven_day_sonnet", "seven_day_sonnet", Some("sonnet")),
        ("seven_day_opus", "seven_day_opus", Some("opus")),
    ];
    for (field, bucket_id, model_group) in windows {
        let Some(window) = payload.get(field).and_then(Value::as_object) else {
            continue;
        };
        let utilization = window
            .get("utilization")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite());
        let resets_at = window.get("resets_at").and_then(parse_timestamp);
        if utilization.is_none() && resets_at.is_none() {
            continue;
        }
        let remaining_fraction = utilization.map(|used| (1.0 - used / 100.0).clamp(0.0, 1.0));
        buckets.push(QuotaBucket {
            bucket_id: bucket_id.to_owned(),
            remaining_fraction,
            resets_at,
            status: status_from_remaining(remaining_fraction),
            model_group: model_group.map(str::to_owned),
        });
    }
    if let Some(window) = payload
        .get("limits")
        .and_then(Value::as_array)
        .and_then(|rows| rows.iter().find(|row| is_fable_window(row)))
    {
        let remaining_fraction = window
            .get("percent")
            .and_then(Value::as_f64)
            .filter(|used| *used >= 0.0)
            .map(|used| (1.0 - used / 100.0).clamp(0.0, 1.0));
        let resets_at = window
            .get("resets_at")
            .filter(|value| valid_claude_reset(value))
            .and_then(parse_timestamp);
        if remaining_fraction.is_some() || resets_at.is_some() {
            buckets.push(QuotaBucket {
                bucket_id: "seven_day_overage_included".to_owned(),
                remaining_fraction,
                resets_at,
                status: status_from_remaining(remaining_fraction),
                model_group: None,
            });
        }
    }
    QuotaReport {
        provider: "claude".to_owned(),
        account: account.to_owned(),
        buckets,
    }
}

pub fn parse_codex_usage_quota(payload: &Value, account: &str, now_secs: u64) -> QuotaReport {
    let mut buckets = Vec::new();
    if let Some(rate_limit) = payload.get("rate_limit").and_then(Value::as_object) {
        for (field, default_bucket) in [
            ("primary_window", "codex-5h"),
            ("secondary_window", "codex-weekly"),
        ] {
            let Some(window) = rate_limit.get(field).and_then(Value::as_object) else {
                continue;
            };
            let bucket_id = match window.get("limit_window_seconds").and_then(Value::as_u64) {
                Some(seconds) if seconds >= 7 * 24 * 3600 - 3600 => "codex-weekly",
                Some(seconds) if (4 * 3600..=6 * 3600).contains(&seconds) => "codex-5h",
                _ => default_bucket,
            };
            let used = window
                .get("used_percent")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite());
            let resets_at = window
                .get("reset_at")
                .and_then(parse_timestamp)
                .or_else(|| {
                    window
                        .get("reset_after_seconds")
                        .and_then(Value::as_u64)
                        .map(|after| now_secs.saturating_add(after))
                });
            if used.is_none() && resets_at.is_none() {
                continue;
            }
            let remaining_fraction = used.map(|percent| (1.0 - percent / 100.0).clamp(0.0, 1.0));
            let status = status_from_remaining(remaining_fraction);
            buckets.push(QuotaBucket {
                bucket_id: bucket_id.to_owned(),
                remaining_fraction,
                resets_at,
                status,
                model_group: None,
            });
        }
    }
    QuotaReport {
        provider: "codex".to_owned(),
        account: account.to_owned(),
        buckets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rfc3339_timestamp_parses_utc_and_offsets() {
        assert_eq!(parse_rfc3339_unix_secs("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_rfc3339_unix_secs("2026-12-15T21:00:00Z"),
            Some(1_797_368_400)
        );
        assert_eq!(
            parse_rfc3339_unix_secs("2026-12-15T16:00:00.500-05:00"),
            Some(1_797_368_400)
        );
        assert_eq!(parse_rfc3339_unix_secs("not-a-timestamp"), None);
    }

    #[test]
    fn parses_antigravity_available_models_quota_response() {
        let payload = json!({
            "models": {
                "gemini-3-pro-high": {
                    "displayName": "Gemini 3 Pro (High)",
                    "quotaInfo": {
                        "remainingFraction": 0.8,
                        "resetTime": "2026-12-15T21:00:00Z"
                    }
                },
                "gemini-3-flash": {
                    "displayName": "Gemini 3 Flash",
                    "quotaInfo": {
                        "remainingFraction": 0.0,
                        "resetTime": "2026-12-15T21:00:00Z"
                    }
                },
                "model-without-quota": {
                    "displayName": "Internal"
                }
            }
        });
        let report = parse_antigravity_quota(&payload, "gemini0");
        assert_eq!(report.provider, "antigravity");
        assert_eq!(report.account, "gemini0");
        assert_eq!(report.buckets.len(), 2);

        assert_eq!(report.buckets[0].bucket_id, "gemini-3-flash");
        assert_eq!(report.buckets[0].remaining_fraction, Some(0.0));
        assert_eq!(report.buckets[0].resets_at, Some(1_797_368_400));
        assert_eq!(report.buckets[0].status.as_deref(), Some("rejected"));
        assert_eq!(
            report.buckets[0].model_group.as_deref(),
            Some("gemini-flash")
        );

        assert_eq!(report.buckets[1].bucket_id, "gemini-3-pro-high");
        assert_eq!(report.buckets[1].remaining_fraction, Some(0.8));
        assert_eq!(report.buckets[1].resets_at, Some(1_797_368_400));
        assert_eq!(report.buckets[1].status.as_deref(), Some("allowed"));
        assert_eq!(report.buckets[1].model_group.as_deref(), Some("gemini-pro"));
    }

    #[test]
    fn codex_weekly_primary_window_is_not_a_five_hour_bucket() {
        let report = parse_codex_usage_quota(
            &json!({"rate_limit": {"primary_window": {
                "limit_window_seconds": 604800,
                "used_percent": 25.0
            }}}),
            "codex0",
            0,
        );
        assert_eq!(report.buckets.len(), 1);
        assert_eq!(report.buckets[0].bucket_id, "codex-weekly");
    }

    #[test]
    fn parses_claude_and_codex_usage_quota_responses() {
        let claude = parse_claude_usage_quota(
            &json!({
                "five_hour": { "utilization": 42.0, "resets_at": "2026-12-15T21:00:00Z" },
                "seven_day": { "utilization": 85.0, "resets_at": "2026-12-20T00:00:00Z" }
            }),
            "work",
        );
        assert_eq!(claude.provider, "claude");
        assert_eq!(claude.account, "work");
        assert_eq!(claude.buckets.len(), 2);
        assert_eq!(claude.buckets[0].bucket_id, "five_hour");
        assert!((claude.buckets[0].remaining_fraction.unwrap() - 0.58).abs() < 1e-9);
        assert_eq!(claude.buckets[0].status.as_deref(), Some("allowed"));
        assert_eq!(claude.buckets[1].bucket_id, "seven_day");
        assert!((claude.buckets[1].remaining_fraction.unwrap() - 0.15).abs() < 1e-9);
        assert_eq!(claude.buckets[1].status.as_deref(), Some("allowed_warning"));

        let codex = parse_codex_usage_quota(
            &json!({
                "rate_limit": {
                    "limit_reached": false,
                    "primary_window": { "used_percent": 25.0, "reset_after_seconds": 600 },
                    "secondary_window": { "used_percent": 100.0, "reset_at": 1797400000 }
                }
            }),
            "default",
            1_797_368_400,
        );
        assert_eq!(codex.provider, "codex");
        assert_eq!(codex.buckets.len(), 2);
        assert_eq!(codex.buckets[0].bucket_id, "codex-5h");
        assert!((codex.buckets[0].remaining_fraction.unwrap() - 0.75).abs() < 1e-9);
        assert_eq!(codex.buckets[0].resets_at, Some(1_797_369_000));
        assert_eq!(codex.buckets[1].bucket_id, "codex-weekly");
        assert_eq!(codex.buckets[1].remaining_fraction, Some(0.0));
        assert_eq!(codex.buckets[1].status.as_deref(), Some("rejected"));
    }

    #[test]
    fn claude_fable_window_comes_only_from_its_weekly_scoped_row() {
        let scoped = |kind: &str, name: &str, percent: Value, resets_at: Value| {
            json!({
                "kind": kind,
                "group": "weekly",
                "percent": percent,
                "resets_at": resets_at,
                "scope": { "model": { "display_name": name } }
            })
        };
        let report = |rows: Value| {
            parse_claude_usage_quota(
                &json!({
                    "extra_usage": { "utilization": 100.0, "resets_at": "2027-01-01T00:00:00Z" },
                    "limits": rows
                }),
                "work",
            )
            .buckets
        };
        let reset = json!("2026-12-20T00:00:00Z");

        let buckets = report(json!([
            { "kind": "weekly_all", "percent": 90, "resets_at": reset, "scope": null },
            scoped("weekly_scoped", "Opus", json!(80), reset.clone()),
            scoped("session", "Fable", json!(70), reset.clone()),
            scoped("weekly_scoped", "Fable", json!(25), reset.clone()),
        ]));
        assert_eq!(
            buckets,
            [QuotaBucket {
                bucket_id: "seven_day_overage_included".to_owned(),
                remaining_fraction: Some(0.75),
                resets_at: parse_rfc3339_unix_secs("2026-12-20T00:00:00Z"),
                status: Some("allowed".to_owned()),
                model_group: None,
            }]
        );

        for used_up in [100, 101] {
            let undated = report(json!([scoped(
                "weekly_scoped",
                "Fable",
                json!(used_up),
                Value::Null
            )]));
            assert_eq!(undated[0].remaining_fraction, Some(0.0));
            assert_eq!(undated[0].resets_at, None);
            assert_eq!(undated[0].status.as_deref(), Some("rejected"));
        }

        for percent in [Value::Null, json!("25"), json!(-1)] {
            let dated = report(json!([scoped(
                "weekly_scoped",
                "Fable",
                percent.clone(),
                reset.clone()
            )]));
            assert_eq!(dated[0].remaining_fraction, None);
            assert_eq!(dated[0].status, None);
            assert!(dated[0].resets_at.is_some());
            let empty = report(json!([scoped(
                "weekly_scoped",
                "Fable",
                percent,
                json!("soon")
            )]));
            assert!(empty.is_empty());
        }
        for rows in [Value::Null, json!({}), json!([null, 1, {}])] {
            assert!(report(rows).is_empty());
        }
        for name in ["Fabled", "Opus", ""] {
            let rows = json!([scoped("weekly_scoped", name, json!(25), reset.clone())]);
            assert!(report(rows).is_empty());
        }
    }

    #[test]
    fn oauth_percentages_and_window_exhaustion_are_independent() {
        let codex = parse_codex_usage_quota(
            &json!({"rate_limit":{
                "limit_reached":true,"primary_window":{"used_percent":100},
                "secondary_window":{"used_percent":5}
            }}),
            "work",
            0,
        );
        assert_eq!(codex.buckets[0].status.as_deref(), Some("rejected"));
        assert_eq!(codex.buckets[1].status.as_deref(), Some("allowed"));
        let claude = parse_claude_usage_quota(&json!({"five_hour":{"utilization":1}}), "work");
        assert_eq!(claude.buckets[0].remaining_fraction, Some(0.99));
        assert_eq!(claude.buckets[0].status.as_deref(), Some("allowed"));
    }

    #[test]
    fn failed_quota_response_never_renders_the_body() {
        use std::io::{BufRead as _, BufReader, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/usage", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            for line in BufReader::new(&stream).lines() {
                if line.unwrap().is_empty() {
                    break;
                }
            }
            write!(stream,"HTTP/1.1 403 Forbidden\r\nContent-Length: 11\r\nConnection: close\r\n\r\nprivatebody").unwrap();
        });
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                nanocode::codex::transport::install_default_rustls_crypto_provider();
                let response = nanocode_http::client().get(url).send().await.unwrap();
                let error = usage_body("Codex", response).await.unwrap_err().to_string();
                assert!(error.contains("403"));
                assert!(!error.contains("privatebody"));
            });
        server.join().unwrap();
    }

    #[test]
    fn omitted_quota_account_does_not_select_a_named_only_pool() {
        let home = std::env::temp_dir().join(format!("quota-{}", nanocode_platform::uuid_v4()));
        let dir = home.join("chatgpt-accounts");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("work.json"),json!({"tokens":{"id_token":"e30.e30.fixture","access_token":"fixture","refresh_token":"fixture","account_id":"work"}}).to_string()).unwrap();
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                assert!(
                    nanocode::codex::auth::load_chatgpt_home_account_from(&home, Some("work"))
                        .is_ok()
                );
                for account in [None, Some("default")] {
                    let error = fetch(QuotaHarness::Codex, account, &home)
                        .await
                        .unwrap_err();
                    assert!(error.to_string().contains("not signed in"));
                }
            });
        std::fs::remove_dir_all(home).unwrap();
    }
}
