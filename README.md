<h1 align="center">nanocode</h1>

<p align="center">
  <a href="https://nanocode.xyz">Site</a> · <a href="https://nanocode.xyz/docs/introduction/getting-started">Docs</a> · <a href="https://nanocode.xyz/experiments">Experiments</a> · <a href="https://nanocode.xyz/cloudflare">Cloudflare Demo</a> · <a href="https://nanocode.xyz/vercel">Vercel Demo</a> · <a href="https://github.com/nanocodexyz/nanocode-durability-bench">Durability Benchmarks</a> · <a href="https://github.com/nanocodexyz/nanocode-eval-results">TB4.1 Evals</a>
</p>

Open-source framework and durable harness for running frontier coding agents in the cloud and locally. Built in Rust and compiled to WebAssembly via [nanocode-ts](https://github.com/nanocodexyz/nanocode-ts), Nanocode runs the Codex, Claude, Antigravity, and Pi harnesses over one durable runtime in a terminal, a server, a Cloudflare Worker, a Vercel Function, a browser tab, or a native app.

Across frontier models on [Terminal Bench 4.1](https://github.com/nanocodexyz/nanocode-eval-results), Nanocode is competitive with each lab's official harness while outperforming existing harnesses by orders of magnitude on durability, resource usage, and cost.

<p align="center">
  <img alt="nc in a terminal: a question about this workspace, one Code Mode cell that reads it, and the answer after 10.5 seconds" src="assets/nc.gif" width="100%" />
</p>

## Architecture

Nanocode 1.0 is built around six ideas:

1. **Harness-model co-design.** Native backends for Codex, Claude, Antigravity, and Pi share one durable runtime and tool layer. Run each model with the prompts, tool schemas, thinking styles, and error formats its lab trained it on, or keep the loop minimal with Pi, and switch harnesses mid-thread as models evolve.
2. **GateLog durability.** Cloud agents are a database problem. Our durability backend, GateLog, models each session as one append-only log backed by SQLite, Postgres, or [Cloudflare Durable Objects](https://github.com/nanocodexyz/durable-cloudflare). Each turn writes one compressed row, moves large tool outputs to side blobs, and writes periodic snapshots so storage, write volume, and resume latency stay flat even at 6,400 turns. Stateless workers execute turns and exit while live UIs and search tail the log asynchronously.
3. **Code Mode and subagents.** Every tool is exposed as an async JavaScript function inside a minimal embedded JS runtime. The model writes one script that fans out with `Promise.all`, spawns durable clean-room subagents with typed `output_contract` schemas, reduces results locally, and puts only the answer in context.
4. **Lazy sandboxes.** Most turns do not need a container. Nanocode runs in-process against a database-backed virtual filesystem with read-only GitHub mounts and copy-on-write edits. The sandbox stack (a POSIX shell with `rg`, `jq`, `awk`, `sed`, and `git`, the Code Mode JS runtime, and Python) compiles to WebAssembly for Cloudflare Workers and Durable Objects and runs natively on Rust hosts. A remote Hand wakes only when a turn needs a native toolchain (`cargo test`, Docker, a browser, or a GPU).
5. **The Hands protocol.** Keep the brain (model loop, GateLog, API keys) in the cloud and split out execution Hands. Any laptop, build server, or GPU box behind NAT or a firewall joins by dialing outbound over WebSocket with zero open ports and no Tailscale or VPN required (optional Tailscale lazy-dial is supported). API keys stay on the brain, and one Code Mode cell can target multiple devices with `hand: "<name>"`.
6. **Built for Machine Payments.** Pay with a ChatGPT or Claude subscription, an API key, or native HTTP `402` [Machine Payments (MPP)](https://mpp.dev) on [Tempo](https://tempo.xyz). Nanocode's MPP proxy handles streaming inference sessions and one-time tool charges under strict spend caps without exposing wallet keys to tools or sandboxes, logging every `payment-receipt` in GateLog.

## Benchmarks and evals

- **Terminal Bench 4.1 ([`nanocode-eval-results`](https://github.com/nanocodexyz/nanocode-eval-results)):** Reproducible with [`nanoeval`](https://github.com/nanocodexyz/nanoeval). At `thinking: max`, Nanocode matches or edges out each lab's official harness at comparable or lower cost per pass while staying durable end to end.
- **Durability and cost ([`nanocode-durability-bench`](https://github.com/nanocodexyz/nanocode-durability-bench)):** Across 100 to 6,400 turns on SQLite, Postgres, and Cloudflare Durable Objects (and against [other durable agent frameworks](https://github.com/nanocodexyz/nanocode-durability-bench/tree/main/results/2026-12-10-durable-frameworks-w)), GateLog writes ~1 row per turn, keeps Durable Objects hibernated during LLM waits, and maintains flat disk growth and fast cold resume.

GateLog makes two deliberate tradeoffs for those numbers: sessions are linear append-only logs rather than in-place branching trees (forking starts a new session from a snapshot), and partial mid-stream output or read-only tool calls are replayed on crash rather than flushed per token while external side effects remain fenced against duplicate execution.

## The CLI

```sh
curl -fsSL https://nanocode.xyz/install | sh
nc
```

`nc` shadows netcat. To keep netcat, install with `curl -fsSL https://nanocode.xyz/install | NANOCODE_NC=0 sh` (Nix: `nanocode-no-nc`) and run `nanocode`.

`nc default` saves the harness, model, thinking and tier every new session starts with: `nc default claude opus high fast`. `nc default` alone shows them and where they come from, and `nc default reset` clears them. `--model`, `--harness`, `--thinking`, `--tier` and `NANOCODE_MODEL` still win for one run.

In the terminal UI, `/default` saves the selected settings for future launches. `/default show` displays the saved settings.

### Stop a run

On Unix, a single `nanocode exec` run stops its managed commands on SIGTERM,
SIGINT, or SIGHUP. Deliberately detached commands can outlive the run.

SIGKILL cannot run cleanup. On Linux, supervisors can run nanocode in a dedicated
cgroup and stop that cgroup to stop the entire local process tree.

### Pair a hand

Start with two terminals on one machine. In the nanocode session, enter `/hands listen 127.0.0.1:0` to open a listener on an available port.

In the other terminal, substitute the printed URL and token. `--name` sets the hand's name, and `-C` sets its starting directory.

```sh
NANOCODE_RUNNER_TOKEN='<printed-token>' nanocode hand '<printed-url>' --name dev -C "$PWD"
```

Use `/hands` to check the connection, then `/hands select dev` to run the session's exec cells on that hand. `/hands select` switches back to local execution.

The listener uses loopback. For a hand on another machine, use a `wss://` endpoint through a TLS proxy. To pair a browser tab, start with `nanocode --tab` and open the printed link.

## The SDK

```sh
cargo add --git https://github.com/nanocodexyz/nanocode nanocode
```

Or in `Cargo.toml`:

```toml
[dependencies]
nanocode = { git = "https://github.com/nanocodexyz/nanocode" }
```

### Bindings and ecosystem

| Component | Repository |
| --- | --- |
| TypeScript / WebAssembly SDK | [nanocode-ts](https://github.com/nanocodexyz/nanocode-ts) |
| Swift, for macOS and iOS | [nanocode-swift](https://github.com/nanocodexyz/nanocode-swift) |
| C, for a game engine or any other host | [libnanocode](https://github.com/nanocodexyz/libnanocode) |
| Cloudflare Workers + Durable Objects deployment | [durable-cloudflare](https://github.com/nanocodexyz/durable-cloudflare) |
| Vercel Workflow deployment | [durable-vercel](https://github.com/nanocodexyz/durable-vercel) |
| Multi-tenant cloud deployment | [nanocloud](https://github.com/nanocodexyz/nanocloud) |
| Evaluation runner (Terminal Bench 4.1) | [nanoeval](https://github.com/nanocodexyz/nanoeval) |
| Autonomous harness optimization | [nanoevolve](https://github.com/nanocodexyz/nanoevolve) |

[The crate layout](crates/README.md) describes the workspace; git history records what each change established.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
