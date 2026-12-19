//! `NanoClimb`: automated clean-reset, qualitative Two-Gate plateau-referee, and asynchronous
//! parallel swarm optimization runner built on [`nanocode`](https://github.com/nanocodexyz/nanocode).
//!
//! `NanoClimb` packages an empirical optimization loop for problems with an objective numeric score:
//! - **Zero-proxy evaluation (`nanoclimb-eval`)**: wraps the repository's ground-truth evaluator in
//!   an isolated throwaway copy outside the worker's directory and promotes new records mid-leg.
//! - **Total amnesia across resets**: every leg runs as an ephemeral `nanocode exec --ephemeral`
//!   session inside a clean workspace stripped of `.git`, ledgers, scratch sweep scripts, and
//!   persistent `HOME` / `~/.claude` / `~/.nanocode` memory.
//! - **Multi-aggression numeric stretch targets**: stateless numeric stretch goals diversify
//!   parallel greedy swarm workers across [`HintTier::Tight`], [`HintTier::Medium`], and
//!   [`HintTier::Bold`] without algorithmic prose anchoring.
//! - **Number-free Two-Gate plateau referee**: polls a stateless same-model referee every `+5%` of
//!   the context window (with a wall-clock fallback for quiet `sleep` loops) and adds `+10%`
//!   mechanical context headroom on stalled waves.

#![cfg(not(target_family = "wasm"))]
#![warn(unreachable_pub)]

pub(crate) mod agent;
pub(crate) mod cli;
pub mod cost;
pub mod error;
pub mod eval;
pub mod plan;
pub mod referee;
pub(crate) mod runner;
pub(crate) mod setup;
pub mod workspace;

pub use cli::{dispatch, main_entry};
pub use cost::NanoUsd;
pub use error::{Error, Result};
pub use plan::{Direction, HintTier, Plan, SwarmMode, select_hint_tier};
pub use referee::{RefereeCheckRecord, min_context_tokens_before_referee};
pub use runner::{IslandState, LegRecord, RunState};

static HOST_SUBCOMMAND: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// Tells the library that it runs as a subcommand of another program, such as `nanocode climb`.
///
/// The worker's `nanoclimb-eval` shim then calls `<this executable> <subcommand> worker-eval`, and
/// the workers run this executable unless `--nc` or `$NANOCLIMB_NC` names another one. Call it
/// once, before [`dispatch`].
pub fn embed(subcommand: &'static str) {
    let _already_set = HOST_SUBCOMMAND.set(subcommand);
}

pub(crate) fn host_subcommand() -> Option<&'static str> {
    HOST_SUBCOMMAND.get().copied()
}
