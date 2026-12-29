# Context windows

Codex, Claude and Antigravity report `payload.context_window` on `model.call.started`.
`AgentEvent::model_call_context_window()` returns the configured capacity in `tokens` and the
optional `auto_compact_token_limit`. The threshold can be lower than the capacity. For example,
Antigravity's Gemini 4 Neon profile has a 1,048,576-token window and a default compaction
threshold of 512,000. Gemini 2 and 3 default to a threshold of 256,000.

Read `usage.input_tokens` on the matching completion for the size of that call's input.
This includes cached tokens. After compaction, the latest sample replaces the previous one.

Older producers may omit the field. A missing threshold leaves the capacity intact.
