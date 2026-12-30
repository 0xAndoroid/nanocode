# Run failures

Read `event.run_failure()?` in Rust or `payload.failure` on a `run.failed`
event. Other events and older payloads return `None`. The existing status,
error message and `RunTerminal` decoder are unchanged.

A 503 with an explicit retry veto can produce this payload fragment.

```json
{"failure":{"kind":"service_unavailable","provider_retryable":false}}
```

- `kind` describes the cause. Provider failures can report `auth`, `rate_limit`,
  `usage_limit`, `service_unavailable`, `request_rejected`,
  `context_window_exceeded`, `timeout`, `transport` or the fallback `provider`.
  Other kinds include `cancelled`, `interrupted`, `execution_policy` and
  `uncertain`. A replay with only an error string reports `unknown`. Some Pi
  failures also retain only an error string. Future kinds decode as `unknown`.
- The Freehand spend cap reports `execution_policy`. Its payload adds `spend_cap`
  with `reached` (`exceeded` or `unpriced`) and `cap_usd`. An exceeded cap also
  reports `spent_usd` and `next_step_usd`, the last step's cost.
- `usage_limit` means the account has exhausted its allowance, quota, credits
  or spend limit. Codex reports this for `usage_limit_reached`, `insufficient_quota`,
  `credit_balance_exhausted` and the spend-limit codes. Other providers may
  report an exhausted allowance as `rate_limit`.
- `provider_retryable` is the backend's decision for the failed provider
  request. Respect `false` even on a 429 or 503. An absent field means the
  backend provided no decision.
- `retry_after_ms` is an optional wait in milliseconds, rounded up. Codex
  reports the time remaining at classification. Claude reports the original
  interval. A veto suppresses the delay.
- `limit_resets_after_ms` is the optional time until a `usage_limit` resets, in
  milliseconds, rounded up. Codex reports it from the provider's
  `resets_in_seconds`, or from `resets_at` as the time remaining at
  classification. Codex ignores malformed reset fields. A retry veto preserves
  the reset time. This field is for reporting. It does not set the credential
  pool cooldown or schedule a retry.

A usage limit with a reset can produce this payload fragment.

```json
{"failure":{"kind":"usage_limit","provider_retryable":false,"limit_resets_after_ms":14400000}}
```

A turn may already have executed tools or committed effects. Even when the
provider request is retryable, check execution state and budget before
resuming. Reconcile uncertain effects before issuing more work.
