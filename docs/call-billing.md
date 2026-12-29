# Call billing

The SDK and `nanocode exec --json` share the same events. Existing readers can ignore optional
payload fields. A missing field means the producer did not supply it.

## Call charges

Codex, Claude and Antigravity attach `payload.billing` to live `model.call.completed` events.
Read it in Rust with `AgentEvent::model_call_billing()`. The service tier reflects the tier
used for pricing, including provider overrides. The existing `speed` field can describe
the request.

```json
{
  "service_tier": "priority",
  "cost_status": "estimated_from_usage",
  "cost_nano_usd": 1680000000
}
```

Each amount covers one call. One dollar equals 1,000,000,000 nano-USD.

| Cost status | Meaning |
| --- | --- |
| `reported_by_provider` | The provider supplied the amount. Zero is a valid price. |
| `estimated_from_usage` | The backend applied its rates to the usage. |
| `unpriced` | The backend lacks a price. The amount is absent. |
| `usage_not_reported` | The backend lacks usage. The amount is absent. |

A status this build does not know decodes as `ModelCallCost::Other` with no amount, whether or
not the producer sent one. Treat it as unpriced. An unknown `service_tier` is still an error.

Hedge input estimates follow the backend's turn pricing. For Claude, a provider charge takes
precedence over the estimate. A recovered response can lack the original hedge or tier.
Calls with `timing.replayed` set to `true` omit `billing`. Skip those calls. Older producers
can also omit the field.

Claude can mix provider charges and estimates in one turn. If one call lacks a provider
charge, Claude estimates the whole turn when rates exist. The final amount can differ from
the sum of the call prices.

Count each call once. Scope `call_index` to the agent and turn. Keep calls marked
`outside_turn_usage` separate. Use a stable caller scope when the event lacks a turn ID.

Treat call sums as provisional. A priced `run.completed` or `run.failed` replaces the turn sum
with `estimated_cost.usd`, an exact decimal string. Warmups can contribute to that total.
Keep charges outside the turn separate. An absent terminal price leaves the provisional sum
unsettled.
