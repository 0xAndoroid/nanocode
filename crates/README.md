# Crate layout

| Directory | Responsibility |
| --- | --- |
| `nanocode/` | The public facade: re-exports and builders |
| `core/` | Values, contracts and plumbing every layer shares |
| `runtime/` | Backend-generic orchestration: agents, subagents, Code Mode, durable sessions, tool selection |
| `backends/<provider>/` | One tree per provider: `client` (wire protocol, authentication, transport), Claude's `tools` and `host`, and the driver crate (agent, prompts, tool assembly, durability format) |
| `integrations/` | Native host adapters: shells and processes, computer use, browsers, sandboxing, MCP, remote hands and runners, stores, telemetry |
| `embed/`, `hand/` | Host runtimes assembled from backends and integrations: the headless embedded session host and the Hand runtime |
| `tui/` | Terminal UI components |
| `../bin/nanocode/` | The `nanocode` / `nc` executable |
| `../bin/cua-driver/` | The macOS computer-use helper |

`scripts/check-dependency-boundaries.mjs` enforces the layering: `core/` depends on nothing above it, `runtime/` only on `core/`, `integrations/` on neither `backends/` nor the facade, and a backend on no other backend and no host implementation. Provider `client` crates stay free of runtime, tool-host, Code Mode and durability dependencies, and `nanocode-types-core` and `nanocode-agent-types` stay free of Tokio.

## core

| Crate | Owns |
| --- | --- |
| `nanocode-types-core` | SDK values and event wire formats |
| `nanocode-types` | Event channels, over `nanocode-types-core` |
| `nanocode-agent-types` | Model, usage and error values |
| `nanocode-cost-fold` | Cost attribution as a pure fold: tokens, dollars and Hand time per step, rolled up by agent, turn, board task and commit |
| `nanocode-live-fold` | Live views as a pure fold: the sync wire frames, views folded from the log into coalesced diffs, diff rings with resume, sealed projections encoded once per access level |
| `nanocode-partitions` | Partitioned ownership without a leader: stable partition hashing, rendezvous assignment over live nodes, fenced per-partition lease rows and the claim/release plan |
| `nanocode-hedge` | Hedged first-byte request policy and the primary-versus-hedge race |
| `nanocode-credential-pool` | A sticky credential pool both backends share: it keeps the active credential and rotates on throttles and rejected logins |
| `nanocode-agent-core` | Agent lifecycle, handles and session contracts |
| `nanocode-durability-core` | `StateStore`, content-addressed payloads, the deterministic state machine, `SqlStore`, `RowStore`, `StagedStore`, `BlobStore` |
| `nanocode-gatelog` | Minimum write set durability (unreleased, opt-in for new sessions): gate records, content-addressed chunks, the live context index, the gate writer rules and the `GateStore` contract |
| `nanocode-workspace-fs` | A versioned virtual workspace: a manifest of content-addressed files changed all-or-nothing under caller caps, its stores, and the shell filesystem over it |
| `nanocode-tool-contracts`, `nanocode-tool-provider` | Tool invocation traits and dynamic tool providers |
| `nanocode-tools`, `nanocode-tools-macros` | The `#[tool]` macro and the crate its expansion names |
| `nanocode-process-contracts` | Portable shell and file host interfaces, `Redactor` |
| `nanocode-platform` | The host interface WASM embedders install |
| `nanocode-sync` | Lock-free primitives: `Atom`, `Mailbox`, `Actor`, `Slot`, `Signal`, `SingleFlight`, ... |
| `nanocode-machine` | `machine!`: a lifecycle declared once as states, wire names and moves, with its stored-state check and fence text |
| `nanocode-http`, `nanocode-zstd`, `nanocode-tls` | HTTP layer contracts and retry rules, a streaming zstd decoder, cached TLS configuration |
| `nanocode-mcp`, `nanocode-mcp-http` | The MCP client: portable session engine; native Streamable HTTP and OAuth |
| `nanocode-google-auth` | Google Cloud access tokens from Application Default Credentials: user, service account, impersonated and workload identity credentials, the metadata server, gcloud |
| `nanocode-model-wire` | One message model over the Anthropic Messages, OpenAI Responses and Gemini wires: request builders, streaming, retries and response events, for the drivers that run any of them (Pi, Freehand) |
| `nanocode-schema` | JSON Schema validation for output contracts |
| `nanocode-home` | The Nanocode home, AGENTS.md and skill discovery, shell detection, user services |
| `nanocode-image`, `nanocode-audio` | Prompt image preparation; audio token accounting |

## runtime

| Crate | Owns |
| --- | --- |
| `nanocode-agent` | `AgentRuntime`, `TurnInbox`, `SessionLog`, session event batching |
| `nanocode-agent-config` | Assembly interfaces, so backends do not depend on `nanocode-agent` |
| `nanocode-subagents` | The task tree: spawning, waiting, messages, residency, completions, budgets, the journal |
| `nanocode-code-mode` | `exec` and `wait`, cell orchestration and replay, the remote hand protocol |
| `nanocode-code-mode-engine` | The QuickJS cell worker pool (native) and stepped execution (WASM) |
| `nanocode-workspace` | A workspace without a machine: the psh shell and file host interfaces over an embedder's filesystem, owned by one worker |
| `nanocode-durability` | Session drivers, the `SessionStore` catalog, `SharedStore`, `MemoryStore`, branches, the record cache |
| `nanocode-gates` | Minimum write set sessions (unreleased, opt-in for new sessions): one writer per session over a `GateStore`, uncertain-append resolution, fencing, reconciliation of open effects, compaction with a caller-set dedupe window |
| `nanocode-tool-host` | The `Tools` builder, tool selection, admission, `FunctionTool`, description pins |
| `nanocode-hands` | Per-call Code Mode targets (workspace, hosted, pool, native, mac), the `HandHost` contract, lazy start and idle release, sha-checked atomic copies |
| `nanocode-live` | Live views over a partitioned log: one follower and one fold per view instance per node, diffs encoded once per access level and shared by every subscribed socket |
| `nanocode-scope` | Resident scopes: a scope's folded state held by its partition's lease owner, commands group-committed through one queue per scope, content-addressed part-level checkpoints, routing to the holder with a deadline |

## backends

| Crate | Owns |
| --- | --- |
| `nanocode-backend-antigravity-client` | The Gemini wire format, SSE streaming, retries, explicit context caching |
| `nanocode-backend-antigravity-tools` | Antigravity's engine tools, their declarations and output formats |
| `nanocode-backend-antigravity` | The Antigravity driver, its pinned prompts, reminders and compaction |
| `nanocode-backend-freehand` | The Freehand driver: its pinned prompt and bash tool, the transcript file the model edits and its durable replacement, the meter and the spend cap |
| `nanocode-backend-grok-client` | Grok Build Responses wire format, SSE streaming, retries and server-side compaction for Grok 5 and Grok 4 |
| `nanocode-backend-grok-tools` | Grok Build coding tools, declarations and output formats |
| `nanocode-backend-grok` | The Grok 5 driver, pinned Grok Build prompts, reasoning replay, RL-trained summary compaction and durability format |
| `nanocode-backend-claude-client` | The Messages wire format, authentication, credential pools, the subscription wire, streaming, message threads |
| `nanocode-backend-claude-tools` | Claude's tool definitions and handlers |
| `nanocode-backend-claude-host` | Claude's tool handlers bound to the tool host and process runner: Bash and background jobs, file tools, Code Mode policy, hand and runner tool sets |
| `nanocode-backend-claude` | The Claude driver, its pinned upstream prompts and tools, durability format |
| `nanocode-backend-codex-client` | The Responses protocol, ChatGPT and API authentication, credential pools, WebSocket and HTTPS transports, gateways, pricing |
| `nanocode-backend-codex` | The Codex driver, built-in tools, compaction, durability format |

### Stream starts

`model.response.started` marks the first provider stream event of a generation attempt, not request dispatch, response headers or a replay. `reasoning.started` marks the first reasoning block or reasoning delta, including empty and redacted blocks. Both carry `model_call_index` but no content.

Retries can repeat these markers for the same call. On a hedged Codex attempt the first observation of each kind wins across both streams, even if the other stream supplies the output. Reading the buffered events again does not repeat the markers.

Neither marker implies visible output. A final reasoning token count alone supplies no reasoning start. The Claude adapter for OpenAI Responses can report reasoning only when it opens a synthetic thinking block, which may be at the end of reasoning.

### Claude refusal fallback

The first `model.refusal_fallback` event of each Claude turn restates the current course, including on reopen. Later events in that turn report transitions. Only a refusal transition can carry a `category`.

`main` and `returned` route requests to the selected model. `serving` routes one request to the fallback `model`. A refusal never falls back to a model that already refused the same request; it ends as an ordinary refusal instead.

Under the default turn-bound scope, a second refusal in the same turn sets `latched` for that turn. The next turn starts on `main`. A cut turn keeps its course on resume.

Under `RefusalFallbackScope::Session`, `latched` holds across turns until a fork, refusal rewind, or compaction without the refused request resets it to `main`.

### Text boundaries

`assistant.text_block_end` closes a nonempty run of `assistant.delta` events. It carries `model_call_index` and, when available, `item_id` and `phase`, but no text. It neither completes a message nor replaces `assistant.message`. Consumers that assemble whole messages can ignore it.

Pi retries within a model call compare visible blocks by ordinal and exact text, independent of delta splits. A repeat of a completed block emits neither its deltas nor its end again. A cut is not an end: a matching unfinished prefix resumes with the suffix, and the provider verdict can still end that block. Changed text and equal text at a later position have their own ends.

After a cut, a Pi retry that diverges from the published prefix restarts the whole block. No marker distinguishes a restart from a resume, so consumers that append each delta can repeat text.

`AssistantText` clears the call's live text on `ModelAttemptRetrying`. Until `assistant.message` arrives, it shows only the suffix of a resumed Pi block and nothing for a replayed block.

| Stream | Boundary |
| --- | --- |
| Claude Messages and pi Anthropic | `content_block_stop` for text. Pi also closes open text at the next block, stop reason or message stop. |
| Codex Responses and pi OpenAI | `response.output_text.done`, with content-part, item or response completion and the next item or tool input as fallbacks. |
| Claude on Responses | The adapter closes text on output-text or message completion, or before opening a function call. |
| Codex on Messages or Chat Completions | The adapters translate a text block stop or the first tool fragment into output-text or content-part completion. |
| Antigravity and pi Google | Gemini streams adjacent text parts without a stop. A thought, function call or successful response end closes the run. A function part may already contain its arguments. |

## integrations

| Crate | Owns |
| --- | --- |
| `nanocode-agent-host` | Native defaults: durable process routing, runner lifecycle, computer use |
| `nanocode-tool-runtime` | Host tool registration, workspace execution, MCP, hands and attachment runners |
| `nanocode-process` | Shell sessions, PTYs, the zsh shell server, warm bash processes |
| `nanocode-mcp-tools` | MCP discovery, catalogs, prepared tools, stdio processes |
| `nanocode-computer` | The `computer` tool over macOS accessibility, Linux AT-SPI, cua-driver and MCP providers; the `cua_repl` tools and browser extension host |
| `nanocode-chatgpt-extension` | Browser tabs through the official ChatGPT extension's native-messaging host |
| `nanocode-sandbox` | Commands confined to read-only paths, one writable directory and an allowlisting egress proxy, optionally each in its own cgroup v2 group with CPU, memory, pids and io limits |
| `nanocode-store-jsonl` | The JSONL journal's reader, kept to migrate old homes into the SQLite gate log |
| `nanocode-store-sqlite` | The native SQLite `Sql` host (one connection on an owning worker thread, WAL, `Synchronous::Full` or `Normal`, blob rows streamed to `SqlSink`) and `open(path, synchronous)`, the sole-writer gate log (`SqlGates::sole`) over it |
| `nanocode-store-sql` | The Postgres `Sql` host (`PgSql` over `PgPool`, on its own wire client) and the `Zstd` page codec for `RowStore::packed` |
| `nanocode-s3` | An S3 client for immutable content-addressed blobs: SigV4 signing, put-if-absent, ranged get, head, delete and presigned URLs |
| `nanocode-kube` | A Kubernetes API client over `nanocode-http`: server-side apply, get, list and watch from a resourceVersion with bookmarks, 410 Gone surfaced for relists, bounded event buffers, a `Transport` trait a fake API server can stand in for, in-cluster ServiceAccount and kubeconfig (token or client certificate) credentials, and typed Deployment, DaemonSet, Service, ConfigMap, Lease and Node |
| `nanocode-observability` | Tracing and OpenTelemetry setup |
| `nanocode-telemetry` | GenAI span export, held request traces, and events as log lines and counters, for a server host's own subscriber |

## Durability

Each backend implements `DurableAgentExt`, `DurableBackendRegistration` and a `CheckpointFormat` in its own `durability` module, and the composed runtime registers them on the store it is given. Native hosts default to the sole-writer SQLite gate log (`nanocode_agent_host::home_gates`: `<home>/gates.sqlite`) in the Nanocode home, which moves an old JSONL journal's sessions into it on first open. `SqlStore`, `RowStore` and `SessionLog` run over any `Sql` host: `nanocode-store-sql` natively, a host's own SQL (Durable Objects, D1, libSQL, sqlite-wasm) on WASM. Memory is the WASM default and is not durable.

## Composition

| Host | Crates |
| --- | --- |
| Native TUI or CLI | `nanocode`, `nanocode-tui`, `nanocode-observability` |
| Native server | `nanocode`, `nanocode-store-sql`, `nanocode-observability` |
| WASM brain | `nanocode` with `default-features = false` (no QuickJS) and a host `Sql` or `StateStore` |
| WASM with local cells | `nanocode` with `local-cells`, built against wasi-sdk |

## WASM

Every reusable crate builds for native and `wasm32-unknown-unknown`. There is no packaged WASM SDK and no wasm-bindgen ABI; bindings live in other repositories. A WASM embedding installs one `Rc<dyn nanocode_platform::Host>` per execution thread, which schedules local futures, implements cancellable sleeps and supplies clocks and secure random bytes. Codex networking goes through `HostTransport` and Claude's through `HttpTransport`; native terminal, filesystem, database, process and telemetry adapters are gated out.

## Replacements and patches

- `nanocode-schema` is an adaptation of Boon (JSON Schema drafts 4 through 2020-12), in place of jsonschema; see [its README](core/schema/README.md).
- `nanocode-mcp` replaces rmcp and oauth2; see [its README](core/mcp/README.md). MCP tool search uses its own BM25 index; see [the scoring contract](integrations/mcp-tools/src/SEARCH.md).
- `nanocode-zstd` decodes zstd responses without a C library.
- `patches/` holds rustls-platform-verifier and iana-time-zone, patched so macOS builds link neither Security.framework nor CoreFoundation.
