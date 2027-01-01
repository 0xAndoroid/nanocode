mod codex;
mod refused;

use std::{
    collections::VecDeque,
    future::Future,
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, Nanocode, PromptRequest, Thinking, Tools,
    antigravity::GoogleBuilder,
    backend::Prompt,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    durability::SessionStore,
};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended, Executor, Task},
    rng::{FNV_OFFSET, Rng, fnv},
    sqlstore::SimSql,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000057ee12";
pub(crate) const TOOL: &str = "hold";
const COMPACTION_TRIGGER: &str = "\"type\":\"compaction_trigger\"";
const SET_THINKING: Thinking = Thinking::High;
const SET_EFFORT: &str = "\"effort\":\"high\"";
const OPEN_THINKING: Thinking = Thinking::Low;
const OPEN_EFFORT: &str = "\"effort\":\"low\"";
const SIDE_QUESTION: &str = "SIDEQUESTION which ledger";
const CUSTOM_MODEL: &str = "sim-custom";
const LONG_RESULT: &str = "held ledger line ";
const LONG_RESULT_REPEATS: usize = nanocode_backend_codex::client::session::TOOL_OUTPUT_TOKEN_LIMIT;
pub(crate) const HELD_IMAGE: &str = concat!(
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ",
    "AAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
);
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const BASE_URL: &str = "http://model.sim/v1";
const STEER_ID: &str = "steer-carried";
const STEER_TEXT: &str = "STEERMARK use the second ledger";
const STEER_MARK: &str = "STEERMARK";
const FIRST_REQUEST: &str = "turn-first";
const NEXT_REQUEST: &str = "turn-next";
const AGAIN_REQUEST: &str = "turn-again";
const OTHER_REQUEST: &str = "turn-other";
const ROUTED_REQUEST: &str = "turn-routed";
const DROPPED_REQUEST: &str = "turn-dropped";
const FACTS_TURN: &str = "NEXTTURN facts-only";
const TURN_ID_KEY: &str = "turn_id";
pub(crate) const CRASH_AFTER: Duration = Duration::from_secs(600);
const POLL: Duration = Duration::from_millis(5);
const EPOCHS_MAX: u64 = 4;
const GATED_TURNS: [&str; 3] = [FIRST_REQUEST, NEXT_REQUEST, AGAIN_REQUEST];
const GEMINI_MODEL: &str = "gemini-4-neon";
const GEMINI_COMPACTION: &str = "Write a continuation summary";
const GEMINI_SET_EFFORT: &str = "\"thinkingLevel\":\"HIGH\"";
const GEMINI_OPEN_EFFORT: &str = "\"thinkingLevel\":\"LOW\"";
const GEMINI_CALL_KEY: &str = "\"request_id\":\"";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarryMutation {
    None,
    CarryAsText,
    IgnoresEarlierRead,
    IgnoresPrunedReceipts,
    CodexExtractUnshifted,
    CodexTurnEnvelopeDropped,
    SteerWaitsRound,
    PassEndSkipsSteerRead,
    CodexFactsResumeExecutes,
    CodexFactsTurnUnseeded,
    CodexCompactionUnclassified,
    CodexSettingsUnrestored,
    CodexResultUntruncated,
    CodexFactsRoundUnreplayed,
    CallBillingReplayed,
    CodexFoldedSettingsOverride,
    CodexFactsSteerReceiptsUnsupported,
    CodexFactsSteerUnwritten,
    CodexFactsSteerFoldIgnored,
    CodexFactsPlacedSteerCarried,
    ClaudeFactsSteerUnwritten,
    ClaudeFactsSteerFoldIgnored,
    ClaudeFactsPlacedSteerCarried,
    ClaudeFactsSteersUnconsumed,
    GatesAbandonSkipped,
    GatesAbandonUndrained,
    GatesSeenIgnored,
    RuntimeGatesUnhooked,
    RuntimeEffectsUngated,
    RuntimeExtractUnbound,
    RuntimeRoutedUnhooked,
    RuntimeResumedUnhooked,
    RuntimeDroppedUnfinished,
    GatesRebuildUnbased,
    GatesCompactionBuffered,
    ClaudeFactsStaleFoldKept,
    ClaudeFoldedDateRefreshed,
    CodexFactsStaleFoldKept,
    ClaudeMaxTokensKeepsThinking,
    ClaudePythonOnlyOffersDirect,
    ClaudeCodeOnlyAnnouncesDirect,
    PythonOnlyNativeSearch,
    PythonOnlyNoHint,
    PiPythonOnlyNoShared,
    CodexPythonOnlyShortOutput,
    PiPythonOnlyNoImage,
    AntigravityPythonOnlyStaleTools,
    ClaudePromptImageUnbounded,
    ClaudePromptImageBoundFirst,
    ClaudePromptValidationSkipped,
    AntigravityFactsResumeExecutes,
    AntigravityFactsTurnUnseeded,
    AntigravityFactsQueuedAbandonSkipped,
    AntigravityFactsQueuedResultIgnored,
    AntigravityFactsRoundUnreplayed,
    AntigravityFactsSteerUnwritten,
    AntigravityFactsSteerFoldIgnored,
    AntigravityFoldedSettingsOverride,
    AntigravityFactsStaleFoldKept,
    GatesNativeResultDropped,
    GatesNativeUsesUnreconciled,
    GatesToolTableDropped,
    GatesSteerReadFromOperations,
    GatesHistoryPendingSteersShown,
    GatesTurnOutputSkipped,
    ClaudeEndAfterToolsIgnored,
    ClaudeEndAfterToolsKeepsSteers,
    ClaudeEndAfterToolsNudgesSilentAnswer,
    ClaudeEndAfterToolsResumesLateResult,
    CodexEndAfterToolsKeepsSteers,
    CodexEndedBatchUnsent,
    AntigravityEndAfterToolsIgnored,
    AntigravityEndAfterToolsKeepsSteers,
    PiEndAfterToolsIgnored,
    PiEndAfterToolsKeepsSteers,
    PreemptLatchKept,
    BeginTurnKeepsPreempt,
    PreemptSkipsFirstHand,
    PreemptForgetsHand,
    ClaudeSteerPreemptsCell,
    CodexSteerPreemptsCell,
    AntigravitySteerPreemptsCell,
    ClaudeNowWaits,
    ClaudeSteerDeadlineIgnored,
    CodexNowWaits,
    CodexSteerDeadlineIgnored,
    AntigravityNowWaits,
    AntigravitySteerDeadlineIgnored,
    PiNowWaits,
    PiSteerDeadlineIgnored,
    PiSteerPreemptsCell,
    ClaudeNowKeepsOutput,
    AntigravityNowKeepsOutput,
    PiNowKeepsOutput,
    CodexNowKeepsOutput,
    CodexCutUnsettled,
    CodexCutUngated,
    GatesCancelLeavesExecuting,
    GatesRenderedLeavesExecuting,
    GatesFactGateReplayed,
    ClaudeCancelLeavesToolUnsettled,
    CodexCancelLeavesToolUnsettled,
}

impl CarryMutation {
    const ALL: &[Self] = &[
        Self::None,
        Self::CarryAsText,
        Self::IgnoresEarlierRead,
        Self::IgnoresPrunedReceipts,
        Self::CodexExtractUnshifted,
        Self::CodexTurnEnvelopeDropped,
        Self::SteerWaitsRound,
        Self::PassEndSkipsSteerRead,
        Self::CodexFactsResumeExecutes,
        Self::CodexFactsTurnUnseeded,
        Self::CodexCompactionUnclassified,
        Self::CodexSettingsUnrestored,
        Self::CodexResultUntruncated,
        Self::CodexFactsRoundUnreplayed,
        Self::CallBillingReplayed,
        Self::CodexFoldedSettingsOverride,
        Self::CodexFactsSteerReceiptsUnsupported,
        Self::CodexFactsSteerUnwritten,
        Self::CodexFactsSteerFoldIgnored,
        Self::CodexFactsPlacedSteerCarried,
        Self::ClaudeFactsSteerUnwritten,
        Self::ClaudeFactsSteerFoldIgnored,
        Self::ClaudeFactsPlacedSteerCarried,
        Self::ClaudeFactsSteersUnconsumed,
        Self::GatesAbandonSkipped,
        Self::GatesAbandonUndrained,
        Self::GatesSeenIgnored,
        Self::RuntimeGatesUnhooked,
        Self::RuntimeEffectsUngated,
        Self::RuntimeExtractUnbound,
        Self::RuntimeRoutedUnhooked,
        Self::RuntimeResumedUnhooked,
        Self::RuntimeDroppedUnfinished,
        Self::GatesRebuildUnbased,
        Self::GatesCompactionBuffered,
        Self::ClaudeFactsStaleFoldKept,
        Self::ClaudeFoldedDateRefreshed,
        Self::CodexFactsStaleFoldKept,
        Self::ClaudeMaxTokensKeepsThinking,
        Self::ClaudePythonOnlyOffersDirect,
        Self::ClaudeCodeOnlyAnnouncesDirect,
        Self::PythonOnlyNativeSearch,
        Self::PythonOnlyNoHint,
        Self::PiPythonOnlyNoShared,
        Self::CodexPythonOnlyShortOutput,
        Self::PiPythonOnlyNoImage,
        Self::AntigravityPythonOnlyStaleTools,
        Self::ClaudePromptImageUnbounded,
        Self::ClaudePromptImageBoundFirst,
        Self::ClaudePromptValidationSkipped,
        Self::AntigravityFactsResumeExecutes,
        Self::AntigravityFactsTurnUnseeded,
        Self::AntigravityFactsQueuedAbandonSkipped,
        Self::AntigravityFactsQueuedResultIgnored,
        Self::AntigravityFactsRoundUnreplayed,
        Self::AntigravityFactsSteerUnwritten,
        Self::AntigravityFactsSteerFoldIgnored,
        Self::AntigravityFoldedSettingsOverride,
        Self::AntigravityFactsStaleFoldKept,
        Self::GatesNativeResultDropped,
        Self::GatesNativeUsesUnreconciled,
        Self::GatesToolTableDropped,
        Self::GatesSteerReadFromOperations,
        Self::GatesHistoryPendingSteersShown,
        Self::GatesTurnOutputSkipped,
        Self::ClaudeEndAfterToolsIgnored,
        Self::ClaudeEndAfterToolsKeepsSteers,
        Self::ClaudeEndAfterToolsNudgesSilentAnswer,
        Self::ClaudeEndAfterToolsResumesLateResult,
        Self::CodexEndAfterToolsKeepsSteers,
        Self::CodexEndedBatchUnsent,
        Self::AntigravityEndAfterToolsIgnored,
        Self::AntigravityEndAfterToolsKeepsSteers,
        Self::PiEndAfterToolsIgnored,
        Self::PiEndAfterToolsKeepsSteers,
        Self::PreemptLatchKept,
        Self::BeginTurnKeepsPreempt,
        Self::PreemptSkipsFirstHand,
        Self::PreemptForgetsHand,
        Self::ClaudeSteerPreemptsCell,
        Self::CodexSteerPreemptsCell,
        Self::AntigravitySteerPreemptsCell,
        Self::ClaudeNowWaits,
        Self::ClaudeSteerDeadlineIgnored,
        Self::CodexNowWaits,
        Self::CodexSteerDeadlineIgnored,
        Self::AntigravityNowWaits,
        Self::AntigravitySteerDeadlineIgnored,
        Self::PiNowWaits,
        Self::PiSteerDeadlineIgnored,
        Self::PiSteerPreemptsCell,
        Self::ClaudeNowKeepsOutput,
        Self::AntigravityNowKeepsOutput,
        Self::PiNowKeepsOutput,
        Self::CodexNowKeepsOutput,
        Self::CodexCutUnsettled,
        Self::CodexCutUngated,
        Self::GatesCancelLeavesExecuting,
        Self::GatesRenderedLeavesExecuting,
        Self::GatesFactGateReplayed,
        Self::ClaudeCancelLeavesToolUnsettled,
        Self::CodexCancelLeavesToolUnsettled,
    ];

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|mutation| mutation.name() == name)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CarryAsText => "carry_steer_as_text",
            Self::IgnoresEarlierRead => "carry_ignores_earlier_read",
            Self::IgnoresPrunedReceipts => "carry_ignores_pruned_receipts",
            Self::CodexExtractUnshifted => "codex_extract_unshifted",
            Self::CodexTurnEnvelopeDropped => "codex_turn_envelope_dropped",
            Self::SteerWaitsRound => "steer_waits_round",
            Self::PassEndSkipsSteerRead => "pass_end_skips_steer_read",
            Self::CodexFactsResumeExecutes => "codex_facts_resume_executes",
            Self::CodexFactsTurnUnseeded => "codex_facts_turn_unseeded",
            Self::CodexCompactionUnclassified => "codex_compaction_unclassified",
            Self::CodexSettingsUnrestored => "codex_settings_unrestored",
            Self::CodexResultUntruncated => "codex_result_untruncated",
            Self::CodexFactsRoundUnreplayed => "codex_facts_round_unreplayed",
            Self::CallBillingReplayed => "call_billing_replayed",
            Self::CodexFoldedSettingsOverride => "codex_folded_settings_override",
            Self::CodexFactsSteerReceiptsUnsupported => "codex_facts_steer_receipts_unsupported",
            Self::CodexFactsSteerUnwritten => "codex_facts_steer_unwritten",
            Self::CodexFactsSteerFoldIgnored => "codex_facts_steer_fold_ignored",
            Self::CodexFactsPlacedSteerCarried => "codex_facts_placed_steer_carried",
            Self::ClaudeFactsSteerUnwritten => "claude_facts_steer_unwritten",
            Self::ClaudeFactsSteerFoldIgnored => "claude_facts_steer_fold_ignored",
            Self::ClaudeFactsPlacedSteerCarried => "claude_facts_placed_steer_carried",
            Self::ClaudeFactsSteersUnconsumed => "claude_facts_steers_unconsumed",
            Self::GatesAbandonSkipped => nanocode_gates::sim::Mutation::AbandonSkipped.name(),
            Self::GatesAbandonUndrained => nanocode_gates::sim::Mutation::AbandonUndrained.name(),
            Self::GatesSeenIgnored => "gates_seen_ignored",
            Self::RuntimeGatesUnhooked => "runtime_gates_unhooked",
            Self::RuntimeEffectsUngated => "runtime_effects_ungated",
            Self::RuntimeExtractUnbound => "runtime_extract_unbound",
            Self::RuntimeRoutedUnhooked => "runtime_routed_unhooked",
            Self::RuntimeResumedUnhooked => "runtime_resumed_unhooked",
            Self::RuntimeDroppedUnfinished => "runtime_dropped_unfinished",
            Self::GatesRebuildUnbased => "gates_rebuild_unbased",
            Self::GatesCompactionBuffered => "gates_compaction_buffered",
            Self::ClaudeFactsStaleFoldKept => "claude_facts_stale_fold_kept",
            Self::ClaudeFoldedDateRefreshed => "claude_folded_date_refreshed",
            Self::CodexFactsStaleFoldKept => "codex_facts_stale_fold_kept",
            Self::ClaudeMaxTokensKeepsThinking => "claude_max_tokens_keeps_thinking",
            Self::ClaudePythonOnlyOffersDirect => "claude_python_only_offers_direct",
            Self::ClaudeCodeOnlyAnnouncesDirect => "claude_code_only_announces_direct",
            Self::PythonOnlyNativeSearch => "python_only_native_search",
            Self::PythonOnlyNoHint => "python_only_no_hint",
            Self::PiPythonOnlyNoShared => "pi_python_only_no_shared",
            Self::CodexPythonOnlyShortOutput => "codex_python_only_short_output",
            Self::PiPythonOnlyNoImage => "pi_python_only_no_image",
            Self::AntigravityPythonOnlyStaleTools => "antigravity_python_only_stale_tools",
            Self::ClaudePromptImageUnbounded => "claude_prompt_image_unbounded",
            Self::ClaudePromptImageBoundFirst => "claude_prompt_image_bound_first",
            Self::ClaudePromptValidationSkipped => "claude_prompt_validation_skipped",
            Self::AntigravityFactsResumeExecutes => "antigravity_facts_resume_executes",
            Self::AntigravityFactsTurnUnseeded => "antigravity_facts_turn_unseeded",
            Self::AntigravityFactsQueuedAbandonSkipped => {
                "antigravity_facts_queued_abandon_skipped"
            }
            Self::AntigravityFactsQueuedResultIgnored => "antigravity_facts_queued_result_ignored",
            Self::AntigravityFactsRoundUnreplayed => "antigravity_facts_round_unreplayed",
            Self::AntigravityFactsSteerUnwritten => "antigravity_facts_steer_unwritten",
            Self::AntigravityFactsSteerFoldIgnored => "antigravity_facts_steer_fold_ignored",
            Self::AntigravityFoldedSettingsOverride => "antigravity_folded_settings_override",
            Self::AntigravityFactsStaleFoldKept => "antigravity_facts_stale_fold_kept",
            Self::GatesNativeResultDropped => "gates_native_result_dropped",
            Self::GatesNativeUsesUnreconciled => "gates_native_uses_unreconciled",
            Self::GatesToolTableDropped => "gates_tool_table_dropped",
            Self::GatesSteerReadFromOperations => "gates_steer_read_from_operations",
            Self::GatesHistoryPendingSteersShown => "gates_history_pending_steers_shown",
            Self::GatesTurnOutputSkipped => "gates_turn_output_skipped",
            Self::ClaudeEndAfterToolsIgnored => "claude_end_after_tools_ignored",
            Self::ClaudeEndAfterToolsKeepsSteers => "claude_end_after_tools_keeps_steers",
            Self::ClaudeEndAfterToolsNudgesSilentAnswer => {
                "claude_end_after_tools_nudges_silent_answer"
            }
            Self::ClaudeEndAfterToolsResumesLateResult => {
                "claude_end_after_tools_resumes_late_result"
            }
            Self::CodexEndAfterToolsKeepsSteers => "codex_end_after_tools_keeps_steers",
            Self::CodexEndedBatchUnsent => "codex_ended_batch_unsent",
            Self::AntigravityEndAfterToolsIgnored => "antigravity_end_after_tools_ignored",
            Self::AntigravityEndAfterToolsKeepsSteers => "antigravity_end_after_tools_keeps_steers",
            Self::PiEndAfterToolsIgnored => "pi_end_after_tools_ignored",
            Self::PiEndAfterToolsKeepsSteers => "pi_end_after_tools_keeps_steers",
            Self::PreemptLatchKept => "preempt_latch_kept",
            Self::BeginTurnKeepsPreempt => "begin_turn_keeps_preempt",
            Self::PreemptSkipsFirstHand => "preempt_skips_first_hand",
            Self::PreemptForgetsHand => "preempt_forgets_hand",
            Self::ClaudeSteerPreemptsCell => "claude_steer_preempts_cell",
            Self::CodexSteerPreemptsCell => "codex_steer_preempts_cell",
            Self::AntigravitySteerPreemptsCell => "antigravity_steer_preempts_cell",
            Self::ClaudeNowWaits => "claude_now_waits",
            Self::ClaudeSteerDeadlineIgnored => "claude_steer_deadline_ignored",
            Self::CodexNowWaits => "codex_now_waits",
            Self::CodexSteerDeadlineIgnored => "codex_steer_deadline_ignored",
            Self::AntigravityNowWaits => "antigravity_now_waits",
            Self::AntigravitySteerDeadlineIgnored => "antigravity_steer_deadline_ignored",
            Self::PiNowWaits => "pi_now_waits",
            Self::PiSteerDeadlineIgnored => "pi_steer_deadline_ignored",
            Self::PiSteerPreemptsCell => "pi_steer_preempts_cell",
            Self::ClaudeNowKeepsOutput => "claude_now_keeps_output",
            Self::AntigravityNowKeepsOutput => "antigravity_now_keeps_output",
            Self::PiNowKeepsOutput => "pi_now_keeps_output",
            Self::CodexNowKeepsOutput => "codex_now_keeps_output",
            Self::CodexCutUnsettled => "codex_cut_unsettled",
            Self::CodexCutUngated => "codex_cut_ungated",
            Self::GatesCancelLeavesExecuting => "gates_cancel_leaves_executing",
            Self::GatesRenderedLeavesExecuting => "gates_rendered_leaves_executing",
            Self::GatesFactGateReplayed => "gates_fact_gate_replayed",
            Self::ClaudeCancelLeavesToolUnsettled => "claude_cancel_leaves_tool_unsettled",
            Self::CodexCancelLeavesToolUnsettled => "codex_cancel_leaves_tool_unsettled",
        }
    }

    const fn antigravity(self) -> nanocode_backend_antigravity::sim::Mutation {
        use nanocode_backend_antigravity::sim::Mutation;
        match self {
            Self::AntigravityFactsResumeExecutes => Mutation::FactsResumeExecutes,
            Self::AntigravityFactsTurnUnseeded => Mutation::FactsTurnUnseeded,
            Self::AntigravityFactsQueuedAbandonSkipped => Mutation::FactsQueuedAbandonSkipped,
            Self::AntigravityFactsQueuedResultIgnored => Mutation::FactsQueuedResultIgnored,
            Self::AntigravityFactsRoundUnreplayed => Mutation::FactsRoundUnreplayed,
            Self::AntigravityFactsSteerUnwritten => Mutation::FactsSteerUnwritten,
            Self::AntigravityFactsSteerFoldIgnored => Mutation::FactsSteerFoldIgnored,
            Self::AntigravityFoldedSettingsOverride => Mutation::FoldedSettingsOverride,
            Self::AntigravityFactsStaleFoldKept => Mutation::FactsStaleFoldKept,
            Self::AntigravityEndAfterToolsIgnored => Mutation::EndAfterToolsIgnored,
            Self::AntigravityEndAfterToolsKeepsSteers => Mutation::EndAfterToolsKeepsSteers,
            Self::AntigravitySteerPreemptsCell => Mutation::SteerPreemptsCell,
            Self::AntigravityNowWaits => Mutation::NowWaits,
            Self::AntigravitySteerDeadlineIgnored => Mutation::SteerDeadlineIgnored,
            Self::AntigravityNowKeepsOutput => Mutation::NowKeepsOutput,
            _ => Mutation::None,
        }
    }

    const fn durability(self) -> nanocode_durability::sim::Mutation {
        match self {
            Self::IgnoresEarlierRead => nanocode_durability::sim::Mutation::CarryIgnoresEarlierRead,
            Self::IgnoresPrunedReceipts => {
                nanocode_durability::sim::Mutation::CarryIgnoresPrunedReceipts
            }
            Self::None
            | Self::CarryAsText
            | Self::CodexExtractUnshifted
            | Self::CodexTurnEnvelopeDropped
            | Self::SteerWaitsRound
            | Self::PassEndSkipsSteerRead
            | Self::CodexFactsResumeExecutes
            | Self::CodexFactsTurnUnseeded
            | Self::CodexCompactionUnclassified
            | Self::CodexSettingsUnrestored
            | Self::CodexResultUntruncated
            | Self::CodexFactsRoundUnreplayed
            | Self::CallBillingReplayed
            | Self::CodexFoldedSettingsOverride
            | Self::CodexFactsSteerReceiptsUnsupported
            | Self::CodexFactsSteerUnwritten
            | Self::CodexFactsSteerFoldIgnored
            | Self::CodexFactsPlacedSteerCarried
            | Self::ClaudeFactsSteerUnwritten
            | Self::ClaudeFactsSteerFoldIgnored
            | Self::ClaudeFactsPlacedSteerCarried
            | Self::ClaudeFactsSteersUnconsumed
            | Self::GatesAbandonSkipped
            | Self::GatesAbandonUndrained
            | Self::GatesSeenIgnored
            | Self::RuntimeGatesUnhooked
            | Self::RuntimeEffectsUngated
            | Self::RuntimeExtractUnbound
            | Self::RuntimeRoutedUnhooked
            | Self::RuntimeResumedUnhooked
            | Self::RuntimeDroppedUnfinished
            | Self::GatesRebuildUnbased
            | Self::GatesCompactionBuffered
            | Self::ClaudeFactsStaleFoldKept
            | Self::ClaudeFoldedDateRefreshed
            | Self::CodexFactsStaleFoldKept
            | Self::AntigravityFactsResumeExecutes
            | Self::AntigravityFactsTurnUnseeded
            | Self::AntigravityFactsQueuedAbandonSkipped
            | Self::AntigravityFactsQueuedResultIgnored
            | Self::AntigravityFactsRoundUnreplayed
            | Self::AntigravityFactsSteerUnwritten
            | Self::AntigravityFactsSteerFoldIgnored
            | Self::AntigravityFoldedSettingsOverride
            | Self::AntigravityFactsStaleFoldKept
            | Self::GatesNativeResultDropped
            | Self::GatesNativeUsesUnreconciled
            | Self::GatesToolTableDropped
            | Self::GatesSteerReadFromOperations
            | Self::GatesHistoryPendingSteersShown
            | Self::GatesTurnOutputSkipped
            | Self::ClaudeEndAfterToolsIgnored
            | Self::ClaudeEndAfterToolsKeepsSteers
            | Self::ClaudeEndAfterToolsNudgesSilentAnswer
            | Self::ClaudeEndAfterToolsResumesLateResult
            | Self::CodexEndAfterToolsKeepsSteers
            | Self::CodexEndedBatchUnsent
            | Self::AntigravityEndAfterToolsIgnored
            | Self::AntigravityEndAfterToolsKeepsSteers
            | Self::PiEndAfterToolsIgnored
            | Self::PiEndAfterToolsKeepsSteers
            | Self::PreemptLatchKept
            | Self::BeginTurnKeepsPreempt
            | Self::PreemptSkipsFirstHand
            | Self::PreemptForgetsHand
            | Self::ClaudeSteerPreemptsCell
            | Self::CodexSteerPreemptsCell
            | Self::AntigravitySteerPreemptsCell
            | Self::ClaudeNowWaits
            | Self::ClaudeSteerDeadlineIgnored
            | Self::CodexNowWaits
            | Self::CodexSteerDeadlineIgnored
            | Self::AntigravityNowWaits
            | Self::AntigravitySteerDeadlineIgnored
            | Self::PiNowWaits
            | Self::PiSteerDeadlineIgnored
            | Self::PiSteerPreemptsCell
            | Self::ClaudeNowKeepsOutput
            | Self::AntigravityNowKeepsOutput
            | Self::PiNowKeepsOutput
            | Self::CodexNowKeepsOutput
            | Self::CodexCutUnsettled
            | Self::CodexCutUngated
            | Self::ClaudeMaxTokensKeepsThinking
            | Self::PythonOnlyNativeSearch
            | Self::PythonOnlyNoHint
            | Self::PiPythonOnlyNoShared
            | Self::CodexPythonOnlyShortOutput
            | Self::PiPythonOnlyNoImage
            | Self::AntigravityPythonOnlyStaleTools
            | Self::ClaudeCodeOnlyAnnouncesDirect
            | Self::ClaudePythonOnlyOffersDirect
            | Self::GatesCancelLeavesExecuting
            | Self::GatesRenderedLeavesExecuting
            | Self::GatesFactGateReplayed
            | Self::ClaudeCancelLeavesToolUnsettled
            | Self::CodexCancelLeavesToolUnsettled
            | Self::ClaudePromptValidationSkipped
            | Self::ClaudePromptImageUnbounded
            | Self::ClaudePromptImageBoundFirst => nanocode_durability::sim::Mutation::None,
        }
    }

    const fn gates(self) -> nanocode_gates::sim::Mutation {
        match self {
            Self::GatesAbandonSkipped => nanocode_gates::sim::Mutation::AbandonSkipped,
            Self::GatesAbandonUndrained => nanocode_gates::sim::Mutation::AbandonUndrained,
            Self::GatesSeenIgnored => nanocode_gates::sim::Mutation::SeenIgnored,
            Self::GatesTurnOutputSkipped => nanocode_gates::sim::Mutation::TurnOutputSkipped,
            Self::GatesRebuildUnbased => nanocode_gates::sim::Mutation::RebuildUnbased,
            Self::GatesCompactionBuffered => nanocode_gates::sim::Mutation::CompactionBuffered,
            Self::GatesNativeResultDropped => nanocode_gates::sim::Mutation::NativeResultDropped,
            Self::GatesNativeUsesUnreconciled => {
                nanocode_gates::sim::Mutation::NativeUsesUnreconciled
            }
            Self::GatesToolTableDropped => nanocode_gates::sim::Mutation::ToolTableDropped,
            Self::GatesSteerReadFromOperations => {
                nanocode_gates::sim::Mutation::SteerReadFromOperations
            }
            Self::GatesHistoryPendingSteersShown => {
                nanocode_gates::sim::Mutation::HistoryPendingSteersShown
            }
            Self::GatesCancelLeavesExecuting => {
                nanocode_gates::sim::Mutation::CancelLeavesExecuting
            }
            Self::GatesFactGateReplayed => nanocode_gates::sim::Mutation::FactGateReplayed,
            Self::GatesRenderedLeavesExecuting => {
                nanocode_gates::sim::Mutation::RenderedLeavesExecuting
            }
            _ => nanocode_gates::sim::Mutation::None,
        }
    }

    const fn gatelog(self) -> nanocode_gatelog::sim::Mutation {
        match self {
            _ => nanocode_gatelog::sim::Mutation::None,
        }
    }

    const fn runtime_gates(self) -> nanocode_agent::gate_log_sim::Mutation {
        match self {
            Self::RuntimeGatesUnhooked => nanocode_agent::gate_log_sim::Mutation::TurnsUnhooked,
            Self::RuntimeEffectsUngated => nanocode_agent::gate_log_sim::Mutation::EffectsUngated,
            Self::RuntimeExtractUnbound => nanocode_agent::gate_log_sim::Mutation::ExtractUnbound,
            _ => nanocode_agent::gate_log_sim::Mutation::None,
        }
    }

    const fn agent_turns(self) -> nanocode_agent::backend::sim::Mutation {
        match self {
            Self::RuntimeRoutedUnhooked => nanocode_agent::backend::sim::Mutation::RoutedUnhooked,
            Self::RuntimeResumedUnhooked => nanocode_agent::backend::sim::Mutation::ResumedUnhooked,
            Self::RuntimeDroppedUnfinished => {
                nanocode_agent::backend::sim::Mutation::DroppedUnfinished
            }
            _ => nanocode_agent::backend::sim::Mutation::None,
        }
    }

    const fn claude(self) -> nanocode::claude::sim::Mutation {
        match self {
            Self::SteerWaitsRound => nanocode::claude::sim::Mutation::SteerWaitsRound,
            Self::ClaudeFactsSteerUnwritten => nanocode::claude::sim::Mutation::FactsSteerUnwritten,
            Self::ClaudeFactsSteerFoldIgnored => {
                nanocode::claude::sim::Mutation::FactsSteerFoldIgnored
            }
            Self::ClaudeFactsPlacedSteerCarried => {
                nanocode::claude::sim::Mutation::FactsPlacedSteerCarried
            }
            Self::ClaudeFactsSteersUnconsumed => {
                nanocode::claude::sim::Mutation::FactsSteersUnconsumed
            }
            Self::ClaudeFactsStaleFoldKept => nanocode::claude::sim::Mutation::FactsStaleFoldKept,
            Self::ClaudeFoldedDateRefreshed => nanocode::claude::sim::Mutation::FoldedDateRefreshed,
            Self::ClaudeMaxTokensKeepsThinking => {
                nanocode::claude::sim::Mutation::MaxTokensKeepsThinking
            }
            Self::ClaudeCodeOnlyAnnouncesDirect => {
                nanocode::claude::sim::Mutation::CodeOnlyAnnouncesDirect
            }
            Self::ClaudePythonOnlyOffersDirect => {
                nanocode::claude::sim::Mutation::PythonOnlyOffersDirect
            }
            Self::ClaudeEndAfterToolsIgnored => {
                nanocode::claude::sim::Mutation::EndAfterToolsIgnored
            }
            Self::ClaudeEndAfterToolsKeepsSteers => {
                nanocode::claude::sim::Mutation::EndAfterToolsKeepsSteers
            }
            Self::ClaudeEndAfterToolsNudgesSilentAnswer => {
                nanocode::claude::sim::Mutation::EndAfterToolsNudgesSilentAnswer
            }
            Self::ClaudeEndAfterToolsResumesLateResult => {
                nanocode::claude::sim::Mutation::EndAfterToolsResumesLateResult
            }
            Self::ClaudeSteerPreemptsCell => nanocode::claude::sim::Mutation::SteerPreemptsCell,
            Self::ClaudeNowWaits => nanocode::claude::sim::Mutation::NowWaits,
            Self::ClaudeSteerDeadlineIgnored => {
                nanocode::claude::sim::Mutation::SteerDeadlineIgnored
            }
            Self::ClaudeNowKeepsOutput => nanocode::claude::sim::Mutation::NowKeepsOutput,
            Self::ClaudeCancelLeavesToolUnsettled => {
                nanocode::claude::sim::Mutation::CancelLeavesToolUnsettled
            }
            Self::ClaudePromptImageUnbounded => {
                nanocode::claude::sim::Mutation::PromptImageUnbounded
            }
            Self::ClaudePromptImageBoundFirst => {
                nanocode::claude::sim::Mutation::PromptImageBoundFirst
            }
            Self::ClaudePromptValidationSkipped => {
                nanocode::claude::sim::Mutation::PromptValidationSkipped
            }
            _ => nanocode::claude::sim::Mutation::None,
        }
    }

    const fn codex(self) -> nanocode_backend_codex::sim::Mutation {
        match self {
            Self::CodexSteerPreemptsCell => {
                nanocode_backend_codex::sim::Mutation::SteerPreemptsCell
            }
            Self::CodexNowWaits => nanocode_backend_codex::sim::Mutation::NowWaits,
            Self::CodexNowKeepsOutput => nanocode_backend_codex::sim::Mutation::NowKeepsOutput,
            Self::CodexCutUnsettled => nanocode_backend_codex::sim::Mutation::CutUnsettled,
            Self::CodexCutUngated => nanocode_backend_codex::sim::Mutation::CutUngated,
            Self::CodexSteerDeadlineIgnored => {
                nanocode_backend_codex::sim::Mutation::SteerDeadlineIgnored
            }
            Self::CodexExtractUnshifted => nanocode_backend_codex::sim::Mutation::ExtractUnshifted,
            Self::CodexTurnEnvelopeDropped => {
                nanocode_backend_codex::sim::Mutation::TurnEnvelopeDropped
            }
            Self::CodexFactsResumeExecutes => {
                nanocode_backend_codex::sim::Mutation::FactsResumeExecutes
            }
            Self::CodexFactsTurnUnseeded => {
                nanocode_backend_codex::sim::Mutation::FactsTurnUnseeded
            }
            Self::CodexCompactionUnclassified => {
                nanocode_backend_codex::sim::Mutation::CompactionUnclassified
            }
            Self::CodexSettingsUnrestored => {
                nanocode_backend_codex::sim::Mutation::SettingsUnrestored
            }
            Self::CodexResultUntruncated => {
                nanocode_backend_codex::sim::Mutation::ResultUntruncated
            }
            Self::CodexFactsRoundUnreplayed => {
                nanocode_backend_codex::sim::Mutation::FactsRoundUnreplayed
            }
            Self::CallBillingReplayed => nanocode_backend_codex::sim::Mutation::CallBillingReplayed,
            Self::CodexFoldedSettingsOverride => {
                nanocode_backend_codex::sim::Mutation::FoldedSettingsOverride
            }
            Self::CodexFactsSteerReceiptsUnsupported => {
                nanocode_backend_codex::sim::Mutation::FactsSteerReceiptsUnsupported
            }
            Self::CodexFactsSteerUnwritten => {
                nanocode_backend_codex::sim::Mutation::FactsSteerUnwritten
            }
            Self::CodexFactsSteerFoldIgnored => {
                nanocode_backend_codex::sim::Mutation::FactsSteerFoldIgnored
            }
            Self::CodexFactsPlacedSteerCarried => {
                nanocode_backend_codex::sim::Mutation::FactsPlacedSteerCarried
            }
            Self::CodexFactsStaleFoldKept => {
                nanocode_backend_codex::sim::Mutation::FactsStaleFoldKept
            }
            Self::CodexEndAfterToolsKeepsSteers => {
                nanocode_backend_codex::sim::Mutation::EndAfterToolsKeepsSteers
            }
            Self::CodexEndedBatchUnsent => {
                nanocode_backend_codex::sim::Mutation::UnsentDeltaCleared
            }
            Self::CodexCancelLeavesToolUnsettled => {
                nanocode_backend_codex::sim::Mutation::CancelLeavesToolUnsettled
            }
            _ => nanocode_backend_codex::sim::Mutation::None,
        }
    }

    const fn pi(self) -> nanocode_backend_pi::sim::Mutation {
        match self {
            Self::PiEndAfterToolsIgnored => {
                nanocode_backend_pi::sim::Mutation::EndAfterToolsIgnored
            }
            Self::PiEndAfterToolsKeepsSteers => {
                nanocode_backend_pi::sim::Mutation::UnreadSteersForgotten
            }
            Self::PiNowWaits => nanocode_backend_pi::sim::Mutation::NowWaits,
            Self::PiSteerDeadlineIgnored => {
                nanocode_backend_pi::sim::Mutation::SteerDeadlineIgnored
            }
            Self::PiSteerPreemptsCell => nanocode_backend_pi::sim::Mutation::SteerPreemptsCell,
            Self::PiNowKeepsOutput => nanocode_backend_pi::sim::Mutation::NowKeepsOutput,
            _ => nanocode_backend_pi::sim::Mutation::None,
        }
    }

    const fn inbox(self) -> nanocode::session_host::inbox_sim::Mutation {
        match self {
            Self::PassEndSkipsSteerRead => {
                nanocode::session_host::inbox_sim::Mutation::PassEndSkipsSteerRead
            }
            _ => nanocode::session_host::inbox_sim::Mutation::None,
        }
    }

    pub fn names() -> String {
        Self::ALL
            .iter()
            .skip(1)
            .map(|mutation| mutation.name())
            .collect::<Vec<_>>()
            .join("|")
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CarryStats {
    pub seeds: u64,
    pub cases: u64,
    pub epochs: u64,
    pub crashes: u64,
    pub model_calls: u64,
    pub fact_requests: u64,
    pub compactions: u64,
    pub gates: u64,
    pub gates_read: u64,
}

impl CarryStats {
    pub const fn add(&mut self, other: &Self) {
        self.seeds += other.seeds;
        self.cases += other.cases;
        self.epochs += other.epochs;
        self.crashes += other.crashes;
        self.model_calls += other.model_calls;
        self.fact_requests += other.fact_requests;
        self.compactions += other.compactions;
        self.gates += other.gates;
        self.gates_read += other.gates_read;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    Gemini,
}

impl Backend {
    const fn compaction(self) -> &'static str {
        match self {
            Self::Gemini => GEMINI_COMPACTION,
            Self::Claude | Self::Codex => COMPACTION_TRIGGER,
        }
    }

    const fn set_effort(self) -> &'static str {
        match self {
            Self::Gemini => GEMINI_SET_EFFORT,
            Self::Claude | Self::Codex => SET_EFFORT,
        }
    }

    const fn open_effort(self) -> &'static str {
        match self {
            Self::Gemini => GEMINI_OPEN_EFFORT,
            Self::Claude | Self::Codex => OPEN_EFFORT,
        }
    }

    const fn ends_prompt(self) -> &'static str {
        match self {
            Self::Gemini => "\\n",
            Self::Claude | Self::Codex => "\"",
        }
    }

    fn logical_turn(self, body: &str) -> Option<u64> {
        match self {
            Self::Gemini => gemini_call(body),
            Self::Claude | Self::Codex => logical_turn(body),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum First {
    Read,
    Unread,
    Rejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Crash {
    Never,
    BetweenTurns,
    WhileCarrying,
    WhileHolding,
}

const BACKENDS: [Backend; 2] = [Backend::Claude, Backend::Codex];
const FIRSTS: [First; 3] = [First::Read, First::Unread, First::Rejected];
const CRASHES: [Crash; 3] = [Crash::Never, Crash::BetweenTurns, Crash::WhileCarrying];
const FACTS_CRASHES: [Crash; 4] = [
    Crash::Never,
    Crash::BetweenTurns,
    Crash::WhileCarrying,
    Crash::WhileHolding,
];

#[derive(Default)]
struct Wire {
    acknowledge: bool,
    batch: bool,
    bodies: Atom<Vec<(String, bool)>>,
    script: Atom<VecDeque<bool>>,
    hang: AtomicBool,
    failing: AtomicBool,
    entered: AtomicBool,
    released: AtomicBool,
    calls: AtomicU64,
    long: AtomicBool,
    image: AtomicBool,
    unkeyed: AtomicU64,
    dispatches: AtomicU64,
}

impl Wire {
    async fn reply(&self, body: &[u8]) -> Option<bool> {
        self.calls.fetch_add(1, Ordering::AcqRel);
        let failing = self.failing.load(Ordering::Acquire);
        let hanging = self.hang.swap(false, Ordering::AcqRel);
        self.bodies.update(|bodies| {
            bodies.push((
                String::from_utf8_lossy(body).into_owned(),
                !failing && !hanging,
            ));
        });
        if hanging {
            std::future::pending::<()>().await;
        }
        (!failing).then(|| self.script.update(VecDeque::pop_front).unwrap_or(false))
    }

    fn plan(&self, replies: &[bool]) {
        self.failing.store(false, Ordering::Release);
        self.script.set(replies.iter().copied().collect());
        self.entered.store(false, Ordering::Release);
        self.released.store(false, Ordering::Release);
    }
}

struct Hold(Arc<Wire>);

impl nanocode::FunctionHandler for Hold {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        self.0.dispatches.fetch_add(1, Ordering::AcqRel);
        if context.effect_key().is_none() {
            self.0.unkeyed.fetch_add(1, Ordering::AcqRel);
        }
        Box::pin(async move {
            self.0.entered.store(true, Ordering::Release);
            while !self.0.released.load(Ordering::Acquire) {
                nanocode_platform::sleep(POLL).await;
            }
            if self.0.image.load(Ordering::Acquire) {
                return Ok(json!({"content": [
                    {"type": "input_text", "text": "held"},
                    {"type": "input_image", "image_url": HELD_IMAGE, "detail": "auto"},
                ]}));
            }
            if self.0.long.load(Ordering::Acquire) {
                return Ok(Value::String(LONG_RESULT.repeat(LONG_RESULT_REPEATS)));
            }
            Ok(Value::String("held".to_owned()))
        })
    }
}

fn tools(
    wire: &Arc<Wire>,
    gate: Option<Arc<dyn nanocode::turnlog::EffectGate>>,
    content: bool,
) -> Tools {
    let builder = Tools::builder().without_defaults().tool(
        nanocode::FunctionTool::new(
            TOOL,
            "Wait until the operator releases the hold",
            json!({"type": "object", "properties": {}}),
            Arc::new(Hold(Arc::clone(wire))),
        )
        .content_results(content),
    );
    match gate {
        Some(gate) => builder.effect_gate(gate),
        None => builder,
    }
    .build()
    .expect("the steer carry tools build")
}

struct ClaudeWire(Arc<Wire>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let Some(tool) = self.0.reply(request.body.as_bytes()).await else {
                return Ok(HttpResponse::new(
                    nanocode_http::types::StatusCode::BAD_REQUEST,
                    json_headers(),
                    Box::pin(nanocode_sync::stream::once(async move {
                        Ok(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "simulated rejection"}}).to_string().into_bytes())
                    })),
                ));
            };
            drop(request);
            let number = self.0.calls.load(Ordering::Acquire);
            let (block, delta, stop) = if tool {
                (
                    json!({"type": "tool_use", "id": format!("toolu_carry{number}"), "name": TOOL, "input": {}}),
                    json!({"type": "input_json_delta", "partial_json": "{}"}),
                    "tool_use",
                )
            } else {
                (
                    json!({"type": "text", "text": ""}),
                    json!({"type": "text_delta", "text": "done"}),
                    "end_turn",
                )
            };
            let mut sse = crate::server::events(
                CLAUDE_MODEL,
                &format!("carry{number}"),
                &block,
                Some(delta),
                stop,
            );
            if tool && self.0.batch && number == 1 {
                let at = sse
                    .find("event: message_delta")
                    .expect("a Claude response ends with a message delta");
                let next = json!({"type":"tool_use", "id":"toolu_queued", "name":TOOL, "input":{}});
                let second = [
                    json!({"type":"content_block_start", "index":1, "content_block":next}),
                    json!({"type":"content_block_delta", "index":1, "delta":{"type":"input_json_delta", "partial_json":"{}"}}),
                    json!({"type":"content_block_stop", "index":1}),
                ];
                for event in second.iter().rev() {
                    sse.insert_str(
                        at,
                        &format!(
                            "event: {}\ndata: {event}\n\n",
                            event["type"].as_str().unwrap()
                        ),
                    );
                }
            }
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

struct GeminiWire(Arc<Wire>);

impl nanocode::http::Sender for GeminiWire {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let Some(tool) = self.0.reply(&body).await else {
                return Ok(nanocode::http::Response::new(
                    nanocode_http::types::StatusCode::BAD_REQUEST,
                    json_headers(),
                    Box::pin(nanocode_sync::stream::once(async move {
                        Ok(json!({"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "simulated rejection"}}).to_string().into_bytes())
                    })),
                ));
            };
            let part = if tool {
                json!({"functionCall": {"name": TOOL, "args": {}}})
            } else {
                json!({"text": "done"})
            };
            let parts = if tool && self.0.batch && self.0.calls.load(Ordering::Acquire) == 1 {
                vec![part.clone(), part]
            } else {
                vec![part]
            };
            let chunk = json!({
                "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
                "modelVersion": GEMINI_MODEL,
            });
            let sse = format!("data: {chunk}\n\n");
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

struct CodexWire(Arc<Wire>);

impl nanocode::http::Layer for CodexWire {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let Some(tool) = self.0.reply(&body).await else {
                return Ok(nanocode::http::Response::new(
                    nanocode_http::types::StatusCode::BAD_REQUEST,
                    json_headers(),
                    Box::pin(nanocode_sync::stream::once(async move {
                        Ok(json!({"error": {"type": "invalid_request_error", "message": "simulated rejection"}}).to_string().into_bytes())
                    })),
                ));
            };
            drop(request);
            let number = self.0.calls.load(Ordering::Acquire);
            let id = format!("resp_carry{number}");
            let compacting = String::from_utf8_lossy(&body).contains(COMPACTION_TRIGGER);
            let item = if compacting {
                json!({
                    "type": "compaction",
                    "id": format!("cmp_carry{number}"),
                    "encrypted_content": format!("COMPACTED{number}"),
                })
            } else if tool {
                json!({
                    "type": "function_call",
                    "id": format!("fc_carry{number}"),
                    "call_id": format!("call_carry{number}"),
                    "name": TOOL,
                    "arguments": "{}",
                })
            } else {
                json!({
                    "type": "message",
                    "id": format!("msg_carry{number}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                })
            };
            let mut events = vec![
                json!({"type": "response.created", "response": {"id": id}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
            ];
            if tool && self.0.batch && number == 1 {
                let next = json!({"type":"function_call", "id":"fc_queued", "call_id":"call_queued", "name":TOOL, "arguments":"{}"});
                events.insert(
                    2,
                    json!({"type":"response.output_item.done", "output_index":1, "item":next}),
                );
            }
            let sse: String = events
                .iter()
                .map(|event| {
                    format!(
                        "event: {}\ndata: {event}\n\n",
                        event
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                    )
                })
                .collect();
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

pub(crate) fn json_headers() -> nanocode_http::types::HeaderMap {
    let mut headers = nanocode_http::types::HeaderMap::new();
    headers.insert(
        nanocode_http::types::header::CONTENT_TYPE,
        nanocode_http::types::HeaderValue::from_static("application/json"),
    );
    headers
}

pub(crate) fn event_stream() -> nanocode_http::types::HeaderMap {
    let mut headers = nanocode_http::types::HeaderMap::new();
    headers.insert(
        nanocode_http::types::header::CONTENT_TYPE,
        nanocode_http::types::HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(
        "request-id",
        nanocode_http::types::HeaderValue::from_static("req_sim"),
    );
    headers
}

fn runtime(
    backend: Backend,
    wire: &Arc<Wire>,
    store: SessionStore,
    gate: Option<Arc<dyn nanocode::turnlog::EffectGate>>,
    explicit: bool,
    stored: bool,
    images: Option<nanocode::SharedBlobStore>,
    gated: Option<Arc<nanocode_gates::GateFacts>>,
) -> Result<Nanocode, String> {
    let builder = Nanocode::builder(crate::context()).runner_management(false);
    let builder = if wire.acknowledge {
        builder.acknowledge_started_turns()
    } else {
        builder
    };
    let builder = match &gated {
        Some(_) => {
            let wire = Arc::clone(wire);
            let content = images.is_some();
            builder.tools_factory(move |_| Ok(tools(&wire, None, content)))
        }
        None => builder.tools(tools(wire, gate, images.is_some())),
    };
    let builder = match images {
        Some(store) => builder.images(nanocode::ImageHistory::default().with_blob_store(store)),
        None => builder,
    };
    let builder = if explicit {
        builder.thinking(Thinking::Low)
    } else {
        builder
    }
    .workspace(std::env::temp_dir());
    let builder = match gated {
        Some(facts) => builder.gates(facts),
        None => builder.durability(store),
    };
    match backend {
        Backend::Claude => {
            let client = ClaudeClient::messages_api(
                BASE_URL,
                "sk-sim",
                Duration::from_secs(10),
                Duration::from_secs(600),
            )
            .map_err(|error| format!("claude client: {error}"))?
            .with_transport(ClaudeWire(Arc::clone(wire)));
            builder.claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true))
        }
        Backend::Codex => {
            let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                .api_base_url(BASE_URL)
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(CodexWire(Arc::clone(wire)))
                .model(codex_model(stored))
                .store(stored)
                .build()
                .map_err(|error| format!("openai client: {error}"))?;
            builder.openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| true))
        }
        Backend::Gemini => builder.google(
            nanocode::antigravity::AntigravityHarness::new()
                .direct_tools_for(|_| true)
                .endpoint(nanocode::antigravity::Endpoint {
                    base_url: "http://model.sim".to_owned(),
                    auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
                    user_agent: "sim".to_owned(),
                    route: nanocode::antigravity::Route::GeminiApi,
                    notice: None,
                })
                .sender(Arc::new(GeminiWire(Arc::clone(wire))))
                .app_data(std::env::temp_dir().join("nanocode-sim-steer-carry")),
        ),
    }
    .build()
    .map_err(|error| format!("runtime build: {error}"))
}

fn codex_model(stored: bool) -> nanocode::codex::Model {
    if stored {
        nanocode::codex::Model::Custom(nanocode::CustomModel::new(CUSTOM_MODEL))
    } else {
        nanocode::codex::Model::Luna
    }
}

async fn open(
    runtime: &Nanocode,
    backend: Backend,
    fresh: bool,
    stored: bool,
    thinking: Option<Thinking>,
) -> Result<nanocode::Agent, String> {
    let opened = if fresh {
        let spawn = runtime.spawn().session_id(SESSION);
        match backend {
            Backend::Claude => {
                spawn
                    .backend::<nanocode::Claude>()
                    .model(nanocode::ClaudeModel::Haiku55)
                    .build()
                    .await
            }
            Backend::Codex => {
                let spawn = spawn
                    .backend::<nanocode::Codex>()
                    .model(codex_model(stored));
                match thinking {
                    Some(thinking) => spawn.thinking(thinking),
                    None => spawn,
                }
                .build()
                .await
            }
            Backend::Gemini => {
                let spawn = spawn
                    .backend::<crate::antigravitydurable::Gemini>()
                    .model(GEMINI_MODEL);
                match thinking {
                    Some(thinking) => spawn.thinking(thinking),
                    None => spawn,
                }
                .build()
                .await
            }
        }
    } else {
        runtime.open_session(SESSION).await
    };
    let (agent, events) = opened.map_err(|error| format!("open: {error}"))?;
    drop(events);
    Ok(agent)
}

fn already_finished(error: &nanocode::NanocodeError) -> bool {
    matches!(error, nanocode::NanocodeError::InvalidRequest(detail) if detail.ends_with("already finished"))
}

async fn first_turn(agent: &nanocode::Agent, wire: &Wire, first: First) -> Result<(), String> {
    wire.plan(match first {
        First::Read => &[true, false],
        First::Unread | First::Rejected => &[true],
    });
    let prompt = "FIRSTTURN look up the balance";
    let turn = match agent
        .prompt(PromptRequest::new(prompt).request_id(FIRST_REQUEST))
        .await
    {
        Ok(turn) => turn,
        Err(error) if already_finished(&error) => return Ok(()),
        Err(error) => return Err(format!("first turn: {error}")),
    };
    while !wire.entered.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    turn.steer_with_id(STEER_ID.to_owned(), Prompt::new(STEER_TEXT))
        .await
        .map_err(|error| format!("steer: {error}"))?;
    if first == First::Unread {
        turn.cancel()
            .await
            .map_err(|error| format!("cancel: {error}"))?;
    }
    if first == First::Rejected {
        wire.failing.store(true, Ordering::Release);
    }
    wire.released.store(true, Ordering::Release);
    let result = turn.result().await;
    match (first, result) {
        (First::Unread, Err(nanocode::NanocodeError::TurnCancelled)) => Ok(()),
        (First::Unread, Ok(_)) => Err("the cancelled turn succeeded".to_owned()),
        (First::Unread | First::Read, Err(error)) => Err(format!("first turn result: {error}")),
        _ => Ok(()),
    }
}

async fn settled_from_store(
    store: &dyn nanocode_durability_core::StateStore,
    what: &str,
) -> Result<(), String> {
    let logs = match nanocode_durability_core::StateStore::facts(store) {
        Some(logs) => logs,
        None => return Ok(()),
    };
    let scoped = logs.scoped(SESSION, true);
    let replay = scoped
        .replay()
        .await
        .map_err(|error| format!("{what}: fact log unreadable: {error}"))?;
    let mut open = Vec::new();
    for (_, fact) in &replay.facts {
        match fact {
            nanocode_durability_core::Fact::Intent(intent) => open.push(intent.call_id.clone()),
            nanocode_durability_core::Fact::EffectResult(result) => {
                open.retain(|call_id| *call_id != result.call_id);
            }
            _ => {}
        }
    }
    if open.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{what} ended with intents {open:?} and no result for them"
    ))
}

async fn settled_gated(facts: &Arc<nanocode_gates::GateFacts>, what: &str) -> Result<(), String> {
    let store = nanocode_gates::GateStateStore::new(Arc::clone(facts));
    let logs = nanocode_durability_core::StateStore::facts(&store)
        .ok_or("a gate log store serves no fact logs")?;
    let replay = logs
        .scoped(SESSION, true)
        .replay()
        .await
        .map_err(|error| format!("gate log facts unreadable: {error}"))?;
    let mut open = Vec::new();
    for (_, fact) in &replay.facts {
        match fact {
            nanocode_durability_core::Fact::Intent(intent) => open.push(intent.call_id.clone()),
            nanocode_durability_core::Fact::EffectResult(result) => {
                open.retain(|call_id| *call_id != result.call_id);
            }
            _ => {}
        }
    }
    if open.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{what} ended with intents {open:?} and no result for them"
    ))
}

async fn completion_order() -> Result<(), String> {
    use nanocode::tools::{ToolInput, ToolOutput};
    use nanocode_durability_core::{
        EffectResult, Fact, Input, InputKind, Marker, ModelOut, Outcome, TurnStatus, Value,
    };
    use nanocode_gatelog::Status;
    use nanocode_tool_host::effects::{EffectCall, EffectClass, EffectGate};

    let store = crate::cold_resume_wire::MeteredGates::paced(
        nanocode_gatelog::MemoryGates::new(),
        Duration::ZERO,
    );
    let facts = nanocode_gates::GateFacts::new(nanocode_gates::GateConfig {
        store: Arc::clone(&store) as nanocode_gates::SharedGates,
        policy: nanocode_gates::Policy {
            codec: nanocode_gatelog::Codec::Plain,
            at_risk: nanocode_gatelog::AtRisk { max: None },
            seen: nanocode_gates::Window::Turns(1),
            thinking: nanocode_gatelog::ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode_gates::Messages::new(vec![TOOL.to_owned()])),
        tools: Arc::new(HoldEffects),
        workspace: None,
    });
    let log = facts.log(SESSION);
    let inline = |value| Value::Inline(serde_json::value::to_raw_value(&value).unwrap());
    log.append_at_tip(Box::new(move |_, sink| {
        sink.append(Fact::Input(Input {
            turn: FIRST_REQUEST.into(),
            kind: InputKind::Prompt,
            value: inline(json!("hold")),
            metadata: inline(json!(null)),
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        }))?;
        let blocks = ["committed", "returned", "executing"]
            .map(|id| json!({"type":"tool_use", "id":id, "name":TOOL, "input":{}}));
        sink.append(Fact::ModelOut(ModelOut {
            turn: FIRST_REQUEST.into(),
            response: inline(json!({"content": blocks})),
            content: None,
            duration_ns: None,
            attempt: None,
            time_to_first_event_ns: None,
            time_to_first_output_ns: None,
            replayed: false,
        }))
    }))
    .await
    .map_err(|error| error.to_string())?;
    for call_id in ["committed", "returned", "executing"] {
        let input = ToolInput::Freeform(String::new());
        let before = facts.before(EffectCall {
            call_id,
            effect: EffectClass::External,
            input: &input,
            session_id: SESSION,
            tool: TOOL,
            turn_id: Some(FIRST_REQUEST),
        });
        if call_id == "committed" {
            let (entered, release) = store.pause_append();
            store.fault_next(nanocode_gatelog::Fault::After);
            match nanocode_sync::future::select(before, Box::pin(entered.wait())).await {
                nanocode_sync::future::Either::Right(((), caller)) => drop(caller),
                nanocode_sync::future::Either::Left(_) => {
                    return Err("effect gate completed before the store answered".into());
                }
            }
            release.fire();
            log.sync().await.map_err(|e| e.to_string())?;
        } else {
            before.await?;
        }
        if facts.key(call_id).is_none() {
            return Err(format!("{call_id} started without a gate key"));
        }
        if call_id != "executing" {
            facts.after(call_id, &ToolOutput::text("done")).await;
        }
    }
    log.append_at_tip(Box::new(move |_, sink| {
        sink.append(Fact::EffectResult(EffectResult {
            call_id: "committed".into(),
            output: inline(json!("done")),
            duration_ns: None,
            status: None,
            tool: None,
            structured_result: None,
        }))
    }))
    .await
    .map_err(|error| error.to_string())?;
    if facts.abandon("committed").await?.is_some() {
        return Err("abandon replaced a buffered result".into());
    }
    if facts
        .abandon("returned")
        .await?
        .is_none_or(|output| output.success)
    {
        return Err("abandon lost a returned call before its result was committed".into());
    }
    let result = serde_json::value::to_raw_value(&json!({})).map_err(|error| error.to_string())?;
    log.append_at_tip(Box::new(move |_, sink| {
        sink.append(Fact::Marker(Marker::Status {
            turn: FIRST_REQUEST.into(),
            status: TurnStatus::Finished {
                last: 0,
                outcome: Outcome::Cancelled,
                result,
                cost_usd: None,
            },
        }))
    }))
    .await
    .map_err(|error| format!("cancel with an executing call: {error}"))?;
    log.ack().await.map_err(|error| error.to_string())?;
    cancelled_gate(&*store, &[Status::Ok, Status::Unknown, Status::Unknown]).await
}

async fn cancelled_gate(
    store: &dyn nanocode_gatelog::GateStore,
    expected: &[nanocode_gatelog::Status],
) -> Result<(), String> {
    use nanocode_gatelog::{Entry, Outcome, Resume, Session};

    let session = Session::new(SESSION);
    let mut resume = Resume::new(session.key());
    let head = store
        .live(&session, &mut resume)
        .await
        .map_err(|error| format!("read cancelled gate: {error}"))?;
    let live = resume.finish(head).map_err(|error| error.to_string())?;
    let results = live.iter().filter_map(|entry| match entry.entry {
        Entry::Result { status, .. } => Some(status),
        _ => None,
    });
    if results.ne(expected.iter().copied()) || !live.open_calls().is_empty() {
        return Err(format!(
            "cancelled gate did not settle all calls with statuses {expected:?}"
        ));
    }
    if !live
        .last()
        .is_some_and(|entry| matches!(entry.entry, Entry::Close(Outcome::Cancelled)))
    {
        return Err("the gate log did not close the turn as cancelled".to_owned());
    }
    Ok(())
}

async fn closed(
    facts: &Arc<nanocode_gates::GateFacts>,
    request_id: &str,
) -> Result<(usize, usize), String> {
    let store = nanocode_gates::GateStateStore::new(Arc::clone(facts));
    let logs = nanocode_durability_core::StateStore::facts(&store)
        .ok_or("a gate log store serves no fact logs")?;
    let replay = logs
        .scoped(SESSION, true)
        .replay()
        .await
        .map_err(|error| format!("gate log facts unreadable: {error}"))?;
    let prompts = replay
        .facts
        .iter()
        .filter(|(_, fact)| {
            matches!(fact, nanocode_durability_core::Fact::Input(input)
                if input.turn == request_id
                    && input.kind == nanocode_durability_core::InputKind::Prompt)
        })
        .count();
    let finished = replay
        .facts
        .iter()
        .filter(|(_, fact)| {
            matches!(fact, nanocode_durability_core::Fact::Marker(
                nanocode_durability_core::Marker::Status {
                    turn,
                    status: nanocode_durability_core::TurnStatus::Finished { .. },
                }) if turn == request_id)
        })
        .count();
    Ok((prompts, finished))
}

async fn lifecycle(case: &Case, wire: &Arc<Wire>, media: &Media) -> Result<(), String> {
    let (store, gated) = media.open(case.store).await?;
    let facts = gated.ok_or("a gated store opened without its gate facts")?;
    let runtime = runtime(
        case.backend,
        wire,
        store,
        None,
        false,
        case.store == Store::StoredCodex,
        None,
        Some(Arc::clone(&facts)),
    )?;
    let agent = open(
        &runtime,
        case.backend,
        true,
        case.store == Store::StoredCodex,
        None,
    )
    .await?;
    wire.plan(&[false]);
    match agent
        .route_prompt_request(PromptRequest::new("OTHERTURN routed").request_id(ROUTED_REQUEST))
        .await
        .map_err(|error| format!("route: {error}"))?
    {
        nanocode::PromptRoute::Started(turn) => {
            turn.result()
                .await
                .map_err(|error| format!("routed turn: {error}"))?;
        }
        nanocode::PromptRoute::Steered => {
            return Err("a prompt routed to an idle session was steered".to_owned());
        }
    }
    wire.plan(&[false]);
    let dropped = agent
        .prompt(PromptRequest::new("OTHERTURN dropped").request_id(DROPPED_REQUEST))
        .await
        .map_err(|error| format!("dropped turn: {error}"))?;
    drop(dropped);
    agent.requests_settled().await;
    drop(agent);
    drop(runtime.shutdown().await);
    for request_id in [ROUTED_REQUEST, DROPPED_REQUEST] {
        let held = closed(&facts, request_id).await?;
        if held != (1, 1) {
            return Err(format!(
                "the runtime-driven gate log holds {request_id}'s prompt {} times and its finish {} times, not once each",
                held.0, held.1
            ));
        }
    }
    Ok(())
}

async fn turns_closed(facts: &Arc<nanocode_gates::GateFacts>) -> Result<(), String> {
    let store = nanocode_gates::GateStateStore::new(Arc::clone(facts));
    let logs = nanocode_durability_core::StateStore::facts(&store)
        .ok_or("a gate log store serves no fact logs")?;
    let replay = logs
        .scoped(SESSION, true)
        .replay()
        .await
        .map_err(|error| format!("gate log facts unreadable: {error}"))?;
    for request_id in [NEXT_REQUEST, AGAIN_REQUEST] {
        let prompts = replay
            .facts
            .iter()
            .filter(|(_, fact)| {
                matches!(fact, nanocode_durability_core::Fact::Input(input)
                    if input.turn == request_id
                        && input.kind == nanocode_durability_core::InputKind::Prompt)
            })
            .count();
        let finished = replay
            .facts
            .iter()
            .filter(|(_, fact)| {
                matches!(fact, nanocode_durability_core::Fact::Marker(
                    nanocode_durability_core::Marker::Status {
                        turn,
                        status: nanocode_durability_core::TurnStatus::Finished { .. },
                    }) if turn == request_id)
            })
            .count();
        if (prompts, finished) != (1, 1) {
            return Err(format!(
                "the runtime-driven gate log holds {request_id}'s prompt {prompts} times and its finish {finished} times, not once each"
            ));
        }
    }
    Ok(())
}

async fn carry_turn(
    agent: &nanocode::Agent,
    wire: &Wire,
    mutation: CarryMutation,
    request_id: &str,
    (hang, hold, facts): (bool, bool, bool),
) -> Result<(), String> {
    wire.plan(if hold { &[true, false] } else { &[false] });
    wire.released.store(!hold, Ordering::Release);
    wire.hang.store(hang, Ordering::Release);
    let request = match mutation {
        _ if facts => PromptRequest::new(format!("{FACTS_TURN} {request_id}"))
            .carry_steer(STEER_ID, Prompt::new(STEER_TEXT)),
        CarryMutation::None
        | CarryMutation::ClaudeEndAfterToolsIgnored
        | CarryMutation::ClaudeEndAfterToolsKeepsSteers
        | CarryMutation::ClaudeEndAfterToolsNudgesSilentAnswer
        | CarryMutation::ClaudeEndAfterToolsResumesLateResult
        | CarryMutation::CodexEndAfterToolsKeepsSteers
        | CarryMutation::CodexEndedBatchUnsent
        | CarryMutation::AntigravityEndAfterToolsIgnored
        | CarryMutation::AntigravityEndAfterToolsKeepsSteers
        | CarryMutation::PiEndAfterToolsIgnored
        | CarryMutation::PiEndAfterToolsKeepsSteers
        | CarryMutation::CodexExtractUnshifted
        | CarryMutation::CodexTurnEnvelopeDropped
        | CarryMutation::SteerWaitsRound
        | CarryMutation::PassEndSkipsSteerRead
        | CarryMutation::PreemptLatchKept
        | CarryMutation::BeginTurnKeepsPreempt
        | CarryMutation::PreemptSkipsFirstHand
        | CarryMutation::PreemptForgetsHand
        | CarryMutation::ClaudeSteerPreemptsCell
        | CarryMutation::CodexSteerPreemptsCell
        | CarryMutation::AntigravitySteerPreemptsCell
        | CarryMutation::ClaudeNowWaits
        | CarryMutation::ClaudeSteerDeadlineIgnored
        | CarryMutation::CodexNowWaits
        | CarryMutation::CodexSteerDeadlineIgnored
        | CarryMutation::AntigravityNowWaits
        | CarryMutation::AntigravitySteerDeadlineIgnored
        | CarryMutation::PiNowWaits
        | CarryMutation::PiSteerDeadlineIgnored
        | CarryMutation::PiSteerPreemptsCell
        | CarryMutation::ClaudeNowKeepsOutput
        | CarryMutation::AntigravityNowKeepsOutput
        | CarryMutation::PiNowKeepsOutput
        | CarryMutation::CodexNowKeepsOutput
        | CarryMutation::CodexCutUnsettled
        | CarryMutation::CodexCutUngated
        | CarryMutation::CodexFactsResumeExecutes
        | CarryMutation::CodexFactsTurnUnseeded
        | CarryMutation::CodexCompactionUnclassified
        | CarryMutation::CodexSettingsUnrestored
        | CarryMutation::CodexResultUntruncated
        | CarryMutation::CodexFactsRoundUnreplayed
        | CarryMutation::CallBillingReplayed
        | CarryMutation::CodexFoldedSettingsOverride
        | CarryMutation::CodexFactsSteerReceiptsUnsupported
        | CarryMutation::CodexFactsSteerUnwritten
        | CarryMutation::CodexFactsSteerFoldIgnored
        | CarryMutation::CodexFactsPlacedSteerCarried
        | CarryMutation::ClaudeFactsSteerUnwritten
        | CarryMutation::ClaudeFactsSteerFoldIgnored
        | CarryMutation::ClaudeFactsPlacedSteerCarried
        | CarryMutation::ClaudeFactsSteersUnconsumed
        | CarryMutation::GatesAbandonSkipped
        | CarryMutation::GatesAbandonUndrained
        | CarryMutation::GatesSeenIgnored
        | CarryMutation::RuntimeGatesUnhooked
        | CarryMutation::RuntimeEffectsUngated
        | CarryMutation::RuntimeExtractUnbound
        | CarryMutation::RuntimeRoutedUnhooked
        | CarryMutation::RuntimeResumedUnhooked
        | CarryMutation::RuntimeDroppedUnfinished
        | CarryMutation::GatesRebuildUnbased
        | CarryMutation::GatesCompactionBuffered
        | CarryMutation::ClaudeFactsStaleFoldKept
        | CarryMutation::ClaudeFoldedDateRefreshed
        | CarryMutation::CodexFactsStaleFoldKept
        | CarryMutation::AntigravityFactsResumeExecutes
        | CarryMutation::AntigravityFactsTurnUnseeded
        | CarryMutation::AntigravityFactsQueuedAbandonSkipped
        | CarryMutation::AntigravityFactsQueuedResultIgnored
        | CarryMutation::AntigravityFactsRoundUnreplayed
        | CarryMutation::AntigravityFactsSteerUnwritten
        | CarryMutation::AntigravityFactsSteerFoldIgnored
        | CarryMutation::AntigravityFoldedSettingsOverride
        | CarryMutation::AntigravityFactsStaleFoldKept
        | CarryMutation::GatesNativeResultDropped
        | CarryMutation::GatesNativeUsesUnreconciled
        | CarryMutation::GatesToolTableDropped
        | CarryMutation::GatesSteerReadFromOperations
        | CarryMutation::GatesHistoryPendingSteersShown
        | CarryMutation::GatesTurnOutputSkipped
        | CarryMutation::ClaudeMaxTokensKeepsThinking
        | CarryMutation::PythonOnlyNativeSearch
        | CarryMutation::PythonOnlyNoHint
        | CarryMutation::PiPythonOnlyNoShared
        | CarryMutation::CodexPythonOnlyShortOutput
        | CarryMutation::PiPythonOnlyNoImage
        | CarryMutation::AntigravityPythonOnlyStaleTools
        | CarryMutation::ClaudeCodeOnlyAnnouncesDirect
        | CarryMutation::ClaudePythonOnlyOffersDirect
        | CarryMutation::GatesCancelLeavesExecuting
        | CarryMutation::GatesRenderedLeavesExecuting
        | CarryMutation::GatesFactGateReplayed
        | CarryMutation::ClaudeCancelLeavesToolUnsettled
        | CarryMutation::CodexCancelLeavesToolUnsettled
        | CarryMutation::ClaudePromptValidationSkipped
        | CarryMutation::ClaudePromptImageUnbounded
        | CarryMutation::ClaudePromptImageBoundFirst => {
            PromptRequest::new("NEXTTURN continue").carry_steer(STEER_ID, Prompt::new(STEER_TEXT))
        }
        CarryMutation::IgnoresEarlierRead | CarryMutation::IgnoresPrunedReceipts => {
            PromptRequest::new("NEXTTURN continue").carry_steer(STEER_ID, Prompt::new(STEER_TEXT))
        }
        CarryMutation::CarryAsText => {
            PromptRequest::new(format!("NEXTTURN continue\n{STEER_TEXT}"))
        }
    }
    .request_id(request_id);
    let turn = match agent.prompt(request).await {
        Ok(turn) => turn,
        Err(error) if already_finished(&error) => return Ok(()),
        Err(error) => return Err(format!("{request_id}: {error}")),
    };
    turn.result()
        .await
        .map(drop)
        .map_err(|error| format!("{request_id} result: {error}"))
}

async fn plain_turn(agent: &nanocode::Agent, wire: &Wire) -> Result<(), String> {
    wire.plan(&[false]);
    let turn = agent
        .prompt(PromptRequest::new("OTHERTURN unrelated").request_id(OTHER_REQUEST))
        .await
        .map_err(|error| format!("other turn: {error}"))?;
    turn.result()
        .await
        .map(drop)
        .map_err(|error| format!("other turn result: {error}"))
}

async fn check_steer_inputs(
    facts: &nanocode_gates::GateFacts,
    turn: &str,
    pending: bool,
    placed: bool,
) -> Result<(), String> {
    use nanocode_durability_core::{Fact, FactLogs, InputKind, Value, pending_after};

    let replay = facts
        .scoped(SESSION, true)
        .replay()
        .await
        .map_err(|error| format!("steer facts unreadable: {error}"))?;
    let kind = InputKind::Steer {
        message_id: Some(STEER_ID.to_owned()),
    };
    let mut counts = (0, 0);
    for (_, fact) in &replay.facts {
        let Fact::Input(input) = fact else { continue };
        if input.kind != kind {
            continue;
        }
        if input.turn != turn {
            return Err(format!(
                "a steer survived in {}, expected {turn}",
                input.turn
            ));
        }
        let Value::Inline(metadata) = &input.metadata else {
            return Err("missing inline steer metadata".to_owned());
        };
        if pending_after(metadata).is_some() {
            counts.0 += 1;
        } else {
            counts.1 += 1;
        }
    }
    let expected = (usize::from(pending), usize::from(placed));
    if counts != expected {
        return Err(format!(
            "{turn} held {counts:?} pending and placed steer inputs, expected {expected:?}"
        ));
    }
    Ok(())
}

async fn read(store: &SessionStore) -> Result<Option<bool>, String> {
    store
        .steer_read(SESSION, STEER_ID)
        .await
        .map_err(|error| format!("steer_read: {error}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Fresh,
    BetweenTurns,
    Compacted,
    Carrying,
    Again,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Store {
    Kv,
    PrunedKv,
    FactsGated,
    FactsExplicit,
    StoredCodex,
}

impl Store {
    const fn facts_only(self) -> bool {
        self.compacts() || matches!(self, Self::StoredCodex)
    }

    const fn compacts(self) -> bool {
        matches!(self, Self::FactsGated | Self::FactsExplicit)
    }
}

struct HoldEffects;

impl nanocode_gates::Tools for HoldEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

type Opened = (SessionStore, Option<Arc<nanocode_gates::GateFacts>>);

struct FactsOnly<S>(S, Arc<AtomicU64>);

impl<S: nanocode_durability_core::StateStore> nanocode_durability_core::StateStore
    for FactsOnly<S>
{
    fn child_scopes(&self) -> Option<Arc<dyn nanocode_durability_core::ChildScopes>> {
        self.0.child_scopes()
    }

    fn memory_budgeted(&self) -> Option<Arc<dyn nanocode_durability_core::MemoryBudgeted>> {
        self.0.memory_budgeted()
    }

    fn facts(&self) -> Option<Arc<dyn nanocode_durability_core::FactLogs>> {
        self.0.facts()
    }

    fn facts_only(&self) -> bool {
        true
    }

    fn payload_kept(&mut self, state_id: &str) {
        self.1.fetch_add(1, Ordering::AcqRel);
        self.0.payload_kept(state_id);
    }

    fn read_record<'a>(
        &'a mut self,
        state_id: &'a str,
        key: &'a str,
    ) -> nanocode_durability_core::StoreFuture<
        'a,
        Result<Option<String>, nanocode_durability_core::StoreError>,
    > {
        self.0.read_record(state_id, key)
    }

    fn read_records<'a>(
        &'a mut self,
        state_id: &'a str,
        keys: &'a [String],
    ) -> nanocode_durability_core::StoreFuture<
        'a,
        Result<Vec<Option<String>>, nanocode_durability_core::StoreError>,
    > {
        self.0.read_records(state_id, keys)
    }

    fn peek<'a>(
        &'a mut self,
        state_id: &'a str,
    ) -> nanocode_durability_core::StoreFuture<
        'a,
        Result<nanocode_durability_core::StoredState, nanocode_durability_core::StoreError>,
    > {
        self.0.peek(state_id)
    }

    fn list_states<'a>(
        &'a mut self,
        limit: usize,
    ) -> nanocode_durability_core::StoreFuture<
        'a,
        Result<Vec<String>, nanocode_durability_core::StoreError>,
    > {
        self.0.list_states(limit)
    }

    fn list_records<'a>(
        &'a mut self,
        state_id: &'a str,
    ) -> nanocode_durability_core::StoreFuture<
        'a,
        Result<Vec<String>, nanocode_durability_core::StoreError>,
    > {
        self.0.list_records(state_id)
    }

    fn owner<'a>(
        &'a mut self,
        state_id: &'a str,
    ) -> nanocode_durability_core::StoreFuture<
        'a,
        Result<Option<nanocode_durability_core::OwnerToken>, nanocode_durability_core::StoreError>,
    > {
        self.0.owner(state_id)
    }

    fn acquire<'a>(
        &'a mut self,
        state_id: &'a str,
        owner_id: nanocode_durability_core::OwnerId,
    ) -> nanocode_durability_core::StoreFuture<
        'a,
        Result<nanocode_durability_core::OwnedState, nanocode_durability_core::StoreError>,
    > {
        self.0.acquire(state_id, owner_id)
    }

    fn replace<'a>(
        &'a mut self,
        state_id: &'a str,
        owner: &'a nanocode_durability_core::OwnerToken,
        expected_revision: u64,
        payload: &'a str,
        records: &'a [nanocode_durability_core::StoreRecord],
    ) -> nanocode_durability_core::StoreFuture<'a, Result<u64, nanocode_durability_core::StoreError>>
    {
        self.1.fetch_add(1, Ordering::AcqRel);
        self.0
            .replace(state_id, owner, expected_revision, payload, records)
    }

    fn commit<'a>(
        &'a mut self,
        state_id: &'a str,
        owner: &'a nanocode_durability_core::OwnerToken,
        expected_revision: u64,
        commit: nanocode_durability_core::StateCommit<'a>,
    ) -> nanocode_durability_core::StoreFuture<
        'a,
        Result<nanocode_durability_core::Committed, nanocode_durability_core::StoreError>,
    > {
        self.1.fetch_add(1, Ordering::AcqRel);
        self.0.commit(state_id, owner, expected_revision, commit)
    }

    fn collect_unreachable<'a>(
        &'a mut self,
        state_id: &'a str,
    ) -> nanocode_durability_core::StoreFuture<'a, Result<(), nanocode_durability_core::StoreError>>
    {
        self.0.collect_unreachable(state_id)
    }

    fn flush(
        &mut self,
    ) -> nanocode_durability_core::StoreFuture<'_, Result<(), nanocode_durability_core::StoreError>>
    {
        self.0.flush()
    }

    fn put_records<'a>(
        &'a mut self,
        state_id: &'a str,
        records: &'a [nanocode_durability_core::StoreRecord],
    ) -> nanocode_durability_core::StoreFuture<'a, Result<bool, nanocode_durability_core::StoreError>>
    {
        self.1.fetch_add(1, Ordering::AcqRel);
        self.0.put_records(state_id, records)
    }
}

struct Case {
    batch: bool,
    backend: Backend,
    first: First,
    crash: Crash,
    store: Store,
}

struct Media {
    kv: SimSql,
    gates: Arc<nanocode_gatelog::MemoryGates>,
    backend: Backend,
}

impl Media {
    fn new(seed: u64, clock: &Arc<Clock>, backend: Backend) -> Self {
        Self {
            kv: SimSql::open(seed, clock),
            gates: Arc::new(nanocode_gatelog::MemoryGates::new()),
            backend,
        }
    }

    fn extract(&self, store: Store) -> Arc<dyn nanocode_gates::Extract> {
        let tools = vec!["python".to_owned()];
        match self.backend {
            Backend::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(tools)),
            Backend::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
                store == Store::StoredCodex,
                tools,
            )),
            Backend::Gemini => {
                Arc::new(nanocode_backend_antigravity::AntigravityExtract::new(tools))
            }
        }
    }

    async fn checked(&self, store: Store) -> Result<Opened, String> {
        let opened = self.open(store).await?;
        if let Some(facts) = &opened.1 {
            facts
                .bind(SESSION, &self.extract(store))
                .map_err(|error| format!("bind the session's extractor: {error}"))?;
        }
        Ok(opened)
    }

    async fn open(&self, store: Store) -> Result<Opened, String> {
        match store {
            Store::FactsGated | Store::FactsExplicit | Store::StoredCodex => {
                let facts = Arc::new(nanocode_gates::GateFacts::new(nanocode_gates::GateConfig {
                    store: Arc::clone(&self.gates) as nanocode_gates::SharedGates,
                    policy: nanocode_gates::Policy {
                        codec: nanocode_gatelog::Codec::Plain,
                        at_risk: nanocode_gatelog::AtRisk { max: None },
                        seen: nanocode_gates::Window::Turns(GATED_TURNS.len() as u64),
                        thinking: nanocode_gatelog::ThinkingRetention::Session,
                    },
                    extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
                    tools: Arc::new(HoldEffects),
                    workspace: None,
                }));
                let opened = nanocode::session_store(nanocode_gates::GateStateStore::new(
                    Arc::clone(&facts),
                ))
                .map_err(|error| format!("session store: {error}"))?;
                Ok((opened, Some(facts)))
            }
            Store::Kv | Store::PrunedKv => {
                let opened = nanocode::session_store(self.kv.store())
                    .map_err(|error| format!("session store: {error}"))?;
                Ok((
                    if store == Store::PrunedKv {
                        opened.with_terminal_receipt_limit(1)
                    } else {
                        opened
                    },
                    None,
                ))
            }
        }
    }
}

#[derive(Default)]
struct Run {
    wrong: Vec<String>,
    epochs: u64,
    crashes: u64,
}

struct Seen {
    stage: Atom<Stage>,
    first_read: Atom<Option<Option<bool>>>,
    refused: Atom<Option<String>>,
    explicit_from: Atom<Option<usize>>,
}

async fn epoch_work(
    case: &Case,
    mutation: CarryMutation,
    wire: &Arc<Wire>,
    media: &Media,
    seen: &Seen,
    explicit: bool,
) -> Result<(), String> {
    let (store, gated) = media.open(case.store).await?;
    let runtime = runtime(
        case.backend,
        wire,
        store.clone(),
        None,
        !case.store.facts_only(),
        case.store == Store::StoredCodex,
        None,
        gated.clone(),
    )?;
    let at = *seen.stage.get();
    let facts = case.store.facts_only();
    let imaged = false;
    wire.long
        .store(case.store.facts_only() && !imaged, Ordering::Release);
    wire.image.store(imaged, Ordering::Release);
    let reopened = explicit && at != Stage::Fresh;
    if reopened && seen.explicit_from.get().is_none() {
        seen.explicit_from
            .set(Some(wire.bodies.read(|bodies| bodies.len())));
    }
    let agent = open(
        &runtime,
        case.backend,
        at == Stage::Fresh || case.store.facts_only(),
        case.store == Store::StoredCodex,
        reopened.then_some(OPEN_THINKING),
    )
    .await?;
    if case.store.facts_only() && at != Stage::Fresh {
        let receipt = agent
            .steer_receipt(STEER_ID.to_owned(), Prompt::new(STEER_TEXT))
            .await
            .map_err(|error| format!("steer_receipt: {error}"))?;
        let carried = case.first == First::Unread && case.crash == Crash::WhileHolding;
        if case.store.compacts() {
            let facts = gated
                .as_ref()
                .ok_or("missing gate facts after compaction")?;
            check_steer_inputs(
                facts,
                NEXT_REQUEST,
                carried && case.backend == Backend::Gemini,
                carried,
            )
            .await?;
        }
        let expected = if case.first != First::Unread || carried {
            nanocode::SteerReceiptStatus::Accepted
        } else {
            nanocode::SteerReceiptStatus::Absent
        };
        if receipt != expected {
            return Err(format!(
                "a reopened facts-only session answered {receipt:?} for the steer, expected {expected:?}"
            ));
        }
    }
    if at == Stage::Fresh {
        first_turn(&agent, wire, case.first).await?;
        if let Some(facts) = &gated {
            if case.first == First::Unread {
                let held = closed(facts, FIRST_REQUEST).await?;
                if held != (1, 1) {
                    return Err(format!(
                        "the cancelled hold had {} prompts and {} finishes",
                        held.0, held.1
                    ));
                }
                settled_gated(facts, "the cancelled turn").await?;
                use nanocode_gatelog::Status;
                let expected: &[Status] = if case.batch {
                    &[Status::Unknown, Status::NotRun]
                } else {
                    &[Status::Unknown]
                };
                cancelled_gate(&*media.gates, expected).await?;
            }
            if case.backend == Backend::Codex && case.first == First::Read {
                codex::check(facts, wire, case.store == Store::StoredCodex).await?;
            }
            check_steer_inputs(
                facts,
                FIRST_REQUEST,
                case.backend != Backend::Gemini || case.first != First::Unread,
                case.first != First::Unread,
            )
            .await?;
        }
        seen.first_read.set(Some(read(&store).await?));
        seen.stage.set(Stage::BetweenTurns);
        if case.crash == Crash::BetweenTurns && !case.store.compacts() {
            return Ok(());
        }
    }
    if case.store == Store::StoredCodex && *seen.stage.get() == Stage::BetweenTurns {
        wire.plan(&[false]);
        agent
            .side_question(SIDE_QUESTION)
            .await
            .map_err(|error| format!("side question: {error}"))?;
    }
    if case.store.compacts() && *seen.stage.get() == Stage::BetweenTurns {
        wire.plan(&[]);
        agent
            .set_thinking(SET_THINKING)
            .await
            .map_err(|error| format!("set thinking: {error}"))?;
        agent
            .compact()
            .await
            .map_err(|error| format!("compact: {error}"))?;
        seen.stage.set(Stage::Compacted);
        if case.crash == Crash::BetweenTurns {
            return Ok(());
        }
    }
    if case.store == Store::PrunedKv {
        plain_turn(&agent, wire).await?;
        if let Err(error) =
            carry_turn(&agent, wire, mutation, NEXT_REQUEST, (false, false, false)).await
        {
            seen.refused.set(Some(error));
        }
        seen.stage.set(Stage::Done);
        return Ok(());
    }
    if let Some(facts) = gated
        .as_ref()
        .filter(|_| *seen.stage.get() == Stage::Carrying)
        && agent
            .interrupted_requests()
            .iter()
            .any(|id| id == NEXT_REQUEST)
    {
        wire.plan(&[false]);
        wire.hang.store(false, Ordering::Release);
        agent
            .resume_interrupted_turns()
            .await
            .map_err(|error| format!("resume the interrupted turn: {error}"))?;
        agent.requests_settled().await;
        let (prompts, finished) = closed(facts, NEXT_REQUEST).await?;
        if finished != 1 {
            return Err(format!(
                "the runtime resumed {NEXT_REQUEST} with its prompt held {prompts} times and finished it {finished} times, not once"
            ));
        }
    }
    if *seen.stage.get() != Stage::Again {
        let before = matches!(*seen.stage.get(), Stage::BetweenTurns | Stage::Compacted);
        let hang = case.crash == Crash::WhileCarrying && before;
        let hold = case.crash == Crash::WhileHolding && before;
        seen.stage.set(Stage::Carrying);
        carry_turn(&agent, wire, mutation, NEXT_REQUEST, (hang, hold, facts)).await?;
        seen.stage.set(Stage::Again);
    }
    carry_turn(&agent, wire, mutation, AGAIN_REQUEST, (false, false, facts)).await?;
    seen.stage.set(Stage::Done);
    Ok(())
}

pub(crate) fn epoch<T>(
    seed: u64,
    clock: &Arc<Clock>,
    label: &str,
    work: impl Future<Output = Result<T, String>>,
) -> (Ended, Option<Result<T, String>>) {
    let result = std::cell::RefCell::new(None);
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, label));
    let task: Task<'_> = Box::pin(async {
        result.replace(Some(work.await));
    });
    let crash_at = clock.now_ns() + u64::try_from(CRASH_AFTER.as_nanos()).unwrap_or(u64::MAX);
    let ended = executor.run(vec![task], Some(crash_at));
    drop(executor);
    loop {
        let spawned = crate::host::spawned();
        if spawned.is_empty() {
            break;
        }
        drop(spawned);
    }
    (ended, result.into_inner())
}

fn simulate_case(seed: u64, case: &Case, mutation: CarryMutation) -> (Run, u64) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let media = Media::new(seed, &clock, case.backend);
    let wire = Arc::new(Wire {
        batch: case.batch,
        ..Wire::default()
    });
    let seen = Seen {
        stage: Atom::new(Stage::Fresh),
        first_read: Atom::new(None),
        refused: Atom::new(None),
        explicit_from: Atom::new(None),
    };
    let explicit = case.store == Store::FactsExplicit;
    let mut run = Run::default();
    let label = format!(
        "steer_carry {:?} {:?} {:?} {:?}",
        case.backend, case.first, case.crash, case.store
    );
    for number in 0..EPOCHS_MAX {
        run.epochs += 1;
        let (ended, result) = epoch(
            seed,
            &clock,
            &format!("{label} {number}"),
            epoch_work(case, mutation, &wire, &media, &seen, explicit),
        );
        match (ended, result) {
            (Ended::Finished, Some(Ok(()))) if *seen.stage.get() == Stage::Done => break,
            (Ended::Finished, Some(Ok(()))) | (Ended::Crashed | Ended::Stuck, _) => {
                run.crashes += 1;
            }
            (Ended::Finished, Some(Err(error))) => {
                run.wrong.push(format!("epoch {number}: {error}"));
                break;
            }
            (Ended::Finished, None) => {
                run.wrong
                    .push(format!("epoch {number} ended without a result"));
                break;
            }
        }
    }
    let calls = wire.calls.load(Ordering::Acquire);
    if !run.wrong.is_empty() {
        return (run, calls);
    }
    let unkeyed = wire.unkeyed.load(Ordering::Acquire);
    if case.store.facts_only() && unkeyed > 0 {
        run.wrong.push(format!(
            "the held tool ran {unkeyed} times without the gate log's effect key"
        ));
        return (run, calls);
    }
    if case.store.facts_only() {
        let checked = epoch(seed, &clock, &format!("{label} gated turns"), async {
            let (_, gated) = media.checked(case.store).await?;
            let facts = gated.ok_or("a gated store opened without its gate facts")?;
            turns_closed(&facts).await
        });
        let checked = match checked {
            (Ended::Finished, Some(Ok(()))) => epoch(
                seed,
                &clock,
                &format!("{label} gated lifecycle"),
                lifecycle(case, &wire, &media),
            ),
            other => other,
        };
        match checked {
            (Ended::Finished, Some(Ok(()))) => {}
            (Ended::Finished, Some(Err(error))) => {
                run.wrong.push(error);
                return (run, calls);
            }
            (ended, _) => {
                run.wrong.push(format!(
                    "the gated turn check ended {ended:?} without a result"
                ));
                return (run, calls);
            }
        }
    }
    if case.store.facts_only() && case.backend == Backend::Gemini {
        let checked = epoch(seed, &clock, &format!("{label} gemini facts"), async {
            let (_, gated) = media.checked(case.store).await?;
            let facts = gated.ok_or("a gated store opened without its gate facts")?;
            settled_gated(&facts, "a gated Antigravity session").await
        });
        match checked {
            (Ended::Finished, Some(Ok(()))) => {}
            (Ended::Finished, Some(Err(error))) => {
                run.wrong.push(error);
                return (run, calls);
            }
            (ended, _) => {
                run.wrong
                    .push(format!("the fact check ended {ended:?} without a result"));
                return (run, calls);
            }
        }
    }
    if case.store.facts_only() {
        let held = epoch(seed, &clock, &format!("{label} steers"), async {
            let (_, gated) = media.checked(case.store).await?;
            let facts = gated.ok_or("a gated store opened without its gate facts")?;
            let held = nanocode_durability_core::FactLog::holds(
                &*facts.log(SESSION),
                &nanocode_durability_core::InputKind::Steer {
                    message_id: Some(STEER_ID.to_owned()),
                },
            )
            .await
            .map_err(|error| format!("holds: {error}"))?;
            Ok(usize::from(held))
        });
        match held {
            (Ended::Finished, Some(Ok(1))) => {}
            (Ended::Finished, Some(Ok(held))) => {
                run.wrong.push(format!(
                    "a facts-only session's log holds the carried steer {held} times, not once"
                ));
                return (run, calls);
            }
            (Ended::Finished, Some(Err(error))) => {
                run.wrong.push(error);
                return (run, calls);
            }
            (ended, _) => {
                run.wrong
                    .push(format!("the steer check ended {ended:?} without a result"));
                return (run, calls);
            }
        }
    }
    let stage = *seen.stage.get();
    if stage != Stage::Done {
        run.wrong.push(format!(
            "the carrying turns stopped at {stage:?} after {EPOCHS_MAX} epochs"
        ));
        return (run, calls);
    }
    if case.batch && case.backend == Backend::Gemini {
        let paired = wire.bodies.read(|bodies| {
            bodies.get(1).is_some_and(|(body, _)| {
                body.matches("outcome unknown").count() == 1
                    && body.matches("Tool not run").count() == 1
                    && body
                        .split_once("outcome unknown")
                        .is_some_and(|(_, rest)| rest.contains("Tool not run"))
            })
        });
        if !paired {
            run.wrong
                .push("Gemini did not see one interrupted hold and one unstarted hold".to_owned());
        }
    }
    if case.store.facts_only() {
        if case.backend == Backend::Claude && case.first == First::Read {
            let expected = 1 + u64::from(case.crash == Crash::WhileHolding);
            let dispatched = wire.dispatches.load(Ordering::Acquire);
            if dispatched != expected {
                run.wrong.push(format!(
                    "Claude dispatched {TOOL} {dispatched} times for {expected} calls"
                ));
            }
            if wire.bodies.read(|bodies| {
                bodies
                    .iter()
                    .any(|(body, _)| body.contains(FACTS_TURN) && body.contains(STEER_MARK))
            }) {
                run.wrong.push(
                    "Claude carried a read steer into a new turn after compaction".to_owned(),
                );
            }
        }
        let ends = case.backend.ends_prompt();
        let marks = [
            STEER_MARK.to_owned(),
            "FIRSTTURN".to_owned(),
            format!("{FACTS_TURN} {NEXT_REQUEST}{ends}"),
            format!("{FACTS_TURN} {AGAIN_REQUEST}{ends}"),
        ];
        for mark in marks {
            let most = wire.bodies.read(|bodies| {
                bodies
                    .iter()
                    .map(|(body, _)| body.matches(&mark).count())
                    .max()
                    .unwrap_or(0)
            });
            if most > 1 {
                run.wrong.push(format!(
                    "a facts-only session's model request held {mark} {most} times"
                ));
            }
        }
        let held = wire
            .bodies
            .read(|bodies| bodies.iter().any(|(body, _)| body.contains(STEER_MARK)));
        if !held {
            run.wrong
                .push("no facts-only model request held the carried steer".to_owned());
        }
        let answered = wire.bodies.read(|bodies| {
            bodies
                .iter()
                .any(|(body, answered)| *answered && body.contains(STEER_MARK))
        });
        if !answered && case.first != First::Rejected {
            run.wrong.push(
                "no facts-only model request that got an answer held the carried steer".to_owned(),
            );
        }
        if case.store.facts_only() && answered {
            let read = check_read(seed, &clock, &media, case.store);
            if read != Some(true) {
                run.wrong.push(format!(
                    "after a model request that got an answer held the carried steer, the gate log's steer_read was {read:?}"
                ));
            }
        }
        let turns = wire.bodies.read(|bodies| {
            bodies
                .iter()
                .filter(|(body, _)| !body.contains(SIDE_QUESTION))
                .filter_map(|(body, _)| {
                    case.backend
                        .logical_turn(body)
                        .map(|turn| (turn, body.contains(case.backend.compaction())))
                })
                .collect::<Vec<_>>()
        });
        if let Some(pair) = turns.windows(2).find(|pair| pair[1].0 < pair[0].0) {
            run.wrong.push(format!(
                "a facts-only session sent logical turn {} after turn {}",
                pair[1].0, pair[0].0
            ));
        }
        if case.store == Store::StoredCodex
            && let Err(error) = wire.bodies.read(|bodies| check_continuation(bodies))
        {
            run.wrong.push(error);
        }
        let opened = seen.explicit_from.get().unwrap_or(usize::MAX);
        let summary =
            |body: &str| case.backend == Backend::Codex && body.contains(case.backend.compaction());
        let unset = wire.bodies.read(|bodies| {
            bodies
                .iter()
                .take(opened)
                .skip_while(|(body, _)| !body.contains(case.backend.compaction()))
                .filter(|(body, _)| !summary(body) && !body.contains(case.backend.set_effort()))
                .count()
        });
        if unset > 0 {
            run.wrong.push(format!(
                "{unset} facts-only requests after the session set its thinking to {SET_THINKING:?} sent another effort"
            ));
        }
        let unopened = wire.bodies.read(|bodies| {
            bodies
                .iter()
                .skip(opened)
                .filter(|(body, _)| !summary(body) && !body.contains(case.backend.open_effort()))
                .count()
        });
        if unopened > 0 {
            run.wrong.push(format!(
                "{unopened} facts-only requests after a reopen that asked for thinking {OPEN_THINKING:?} sent another effort"
            ));
        }
        if let Some(pair) = turns
            .windows(2)
            .filter(|_| case.backend != Backend::Gemini)
            .find(|pair| pair[0].1 && !pair[1].1 && pair[1].0 <= pair[0].0)
        {
            run.wrong.push(format!(
                "a facts-only session sent turn {} after a compaction in turn {}",
                pair[1].0, pair[0].0
            ));
        }
        return (run, calls);
    }
    let expected = Some(Some(case.first != First::Unread));
    let before = *seen.first_read.get();
    if before != expected {
        run.wrong.push(format!(
            "after the first turn steer_read was {before:?}, expected {expected:?}"
        ));
    }
    let most = wire.bodies.read(|bodies| {
        bodies
            .iter()
            .map(|(body, _)| body.matches(STEER_MARK).count())
            .max()
            .unwrap_or(0)
    });
    if case.store == Store::PrunedKv {
        let refused = seen.refused.get();
        if !refused
            .as_deref()
            .is_some_and(|error| error.contains("cannot be carried"))
        {
            run.wrong.push(format!(
                "carrying a steer whose read receipt was pruned ended {refused:?}, not refused"
            ));
        }
        if most > 1 {
            run.wrong.push(format!(
                "after pruning, a model request held the steer {most} times"
            ));
        }
        return (run, calls);
    }
    if most != 1 {
        run.wrong.push(format!(
            "the session's model requests held the steer at most {most} times, not once"
        ));
    }
    let answered = wire.bodies.read(|bodies| {
        bodies
            .iter()
            .any(|(body, answered)| *answered && body.contains(STEER_MARK))
    });
    if !answered && case.first != First::Rejected {
        run.wrong
            .push("no model request that got an answer held the steer".to_owned());
    }
    let after = check_read(seed, &clock, &media, case.store);
    if after != Some(true) {
        run.wrong
            .push(format!("after the carrying turns steer_read was {after:?}"));
    }
    (run, calls)
}

fn gemini_call(body: &str) -> Option<u64> {
    let start = body.find(GEMINI_CALL_KEY)? + GEMINI_CALL_KEY.len();
    let id = body[start..].split('"').next()?;
    id.rsplit('-').next()?.parse().ok()
}

pub(crate) fn logical_turn(body: &str) -> Option<u64> {
    let start = body.find(TURN_ID_KEY)? + TURN_ID_KEY.len();
    let id = body[start..]
        .trim_start_matches(['\\', '"', ':'])
        .split(['\\', '"'])
        .next()?;
    id.rsplit(':').next()?.parse().ok()
}

fn check_read(seed: u64, clock: &Arc<Clock>, media: &Media, store: Store) -> Option<bool> {
    let seen = Atom::new(None);
    let (_, result) = epoch(seed, clock, "steer_carry read", async {
        let (opened, _) = media.open(store).await?;
        seen.set(read(&opened).await?);
        Ok(())
    });
    result.and_then(Result::ok).and(*seen.get())
}

struct Outcome {
    digest: u64,
    stats: CarryStats,
    wrong: Option<String>,
}

fn check_continuation(bodies: &[(String, bool)]) -> Result<(), String> {
    let mut previous = None;
    let mut side = 0;
    for (index, (body, answered)) in bodies.iter().enumerate() {
        let request: Value = serde_json::from_str(body).map_err(|error| error.to_string())?;
        let actual = request.get("previous_response_id");
        if body.contains(SIDE_QUESTION) {
            side += 1;
            if actual.is_some() {
                return Err("a side question continued the main Codex response".to_owned());
            }
        } else {
            if actual != previous.as_ref() {
                return Err(format!(
                    "Codex request {index} continued {actual:?}, expected {previous:?}"
                ));
            }
            if *answered {
                previous = Some(Value::String(format!("resp_carry{}", index + 1)));
            }
        }
    }
    if side != 1 {
        return Err(format!("expected one Codex side question, saw {side}"));
    }
    Ok(())
}

fn check_codex_envelope() -> Result<(), String> {
    use nanocode_gates::Extract;
    let extract = nanocode_backend_codex::durability::CodexExtract::new(true, Vec::new());
    let response = json!({"id":"resp_carry", "model":CUSTOM_MODEL, "status":"completed",
        "usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}, "output":[]});
    let raw = serde_json::value::to_raw_value(&response).map_err(|e| e.to_string())?;
    let blocks = extract.blocks(&raw)?.blocks;
    let actual: Value =
        serde_json::from_str(extract.response(&blocks)?.get()).map_err(|e| e.to_string())?;
    if actual != response {
        return Err(format!(
            "the Codex gate log changed the response envelope: {actual}"
        ));
    }
    Ok(())
}

fn simulate(seed: u64, mutation: CarryMutation) -> Outcome {
    nanocode_durability::sim::mutate(mutation.durability());
    nanocode::claude::sim::mutate(mutation.claude());
    nanocode_backend_codex::sim::mutate(mutation.codex());
    nanocode_backend_antigravity::sim::mutate(mutation.antigravity());
    nanocode_backend_pi::sim::mutate(mutation.pi());
    nanocode::session_host::inbox_sim::mutate(mutation.inbox());
    nanocode_gates::sim::mutate(mutation.gates());
    nanocode_gatelog::sim::mutate(mutation.gatelog());
    nanocode_agent::gate_log_sim::mutate(mutation.runtime_gates());
    nanocode_agent::backend::sim::mutate(mutation.agent_turns());
    let mut stats = CarryStats {
        seeds: 1,
        ..CarryStats::default()
    };
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    if nanocode_gatelog::formats::codex_turns_written()
        && let Err(error) = check_codex_envelope()
    {
        wrong.push(error);
    }
    let mut cases = Vec::new();
    for backend in BACKENDS {
        for first in FIRSTS {
            for crash in CRASHES {
                cases.push(Case {
                    batch: false,
                    backend,
                    first,
                    crash,
                    store: Store::Kv,
                });
            }
        }
    }
    for backend in BACKENDS {
        cases.push(Case {
            batch: false,
            backend,
            first: First::Read,
            crash: Crash::Never,
            store: Store::PrunedKv,
        });
    }
    for backend in [Backend::Claude, Backend::Codex, Backend::Gemini] {
        for first in FIRSTS {
            for crash in FACTS_CRASHES {
                cases.push(Case {
                    batch: false,
                    backend,
                    first,
                    crash,
                    store: Store::FactsGated,
                });
            }
        }
    }
    for backend in [Backend::Claude, Backend::Codex, Backend::Gemini] {
        cases.push(Case {
            batch: true,
            backend,
            first: First::Unread,
            crash: Crash::Never,
            store: Store::FactsGated,
        });
    }
    for backend in [Backend::Codex, Backend::Gemini] {
        cases.push(Case {
            batch: false,
            backend,
            first: First::Read,
            crash: Crash::BetweenTurns,
            store: Store::FactsExplicit,
        });
    }
    cases.push(Case {
        batch: false,
        backend: Backend::Codex,
        first: First::Read,
        crash: Crash::BetweenTurns,
        store: Store::StoredCodex,
    });
    for case in &cases {
        let (run, calls) = simulate_case(seed, case, mutation);
        stats.cases += 1;
        stats.epochs += run.epochs;
        stats.crashes += run.crashes;
        stats.model_calls += calls;
        let name = format!(
            "{:?} {:?} {:?} {:?} batch={}",
            case.backend, case.first, case.crash, case.store, case.batch
        );
        digest = fnv(
            digest,
            format!("{name} {} {} {calls}", run.epochs, run.crashes).as_bytes(),
        );
        if !run.wrong.is_empty() {
            wrong.push(format!("{name}: {}", run.wrong.join("; ")));
        }
    }
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    stats.cases += 1;
    match epoch(seed, &clock, "gate completion order", completion_order()) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => wrong.push(error),
        (ended, _) => wrong.push(format!("gate completion order check ended {ended:?}")),
    }
    stats.cases += 1;
    match crate::steerorder::check(seed, &clock) {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("steer_order {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    nanocode_tool_host::sim::mutate(match mutation {
        CarryMutation::PreemptLatchKept => nanocode_tool_host::sim::Mutation::PreemptLatchKept,
        CarryMutation::BeginTurnKeepsPreempt => {
            nanocode_tool_host::sim::Mutation::BeginTurnKeepsPreempt
        }
        _ => nanocode_tool_host::sim::Mutation::None,
    });
    nanocode_code_mode::sim::mutate(match mutation {
        CarryMutation::PreemptSkipsFirstHand => {
            nanocode_code_mode::sim::Mutation::PreemptSkipsFirstHand
        }
        CarryMutation::PreemptForgetsHand => nanocode_code_mode::sim::Mutation::PreemptForgetsHand,
        _ => nanocode_code_mode::sim::Mutation::None,
    });
    let preempt = crate::steerpreempt::check(seed, &clock);
    nanocode_tool_host::sim::mutate(nanocode_tool_host::sim::Mutation::None);
    nanocode_code_mode::sim::mutate(nanocode_code_mode::sim::Mutation::None);
    match preempt {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("steer_preempt {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    match crate::endaftertools::check(seed, &clock) {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("end_after_tools {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    match crate::steercell::check(seed, &clock) {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("steer_cell {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    match crate::steerread::check(seed) {
        Ok((calls, read)) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("steer_read {calls} {read:016x}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    nanocode::claude::sim::mutate(mutation.claude());
    let maxtokens = crate::maxtokens::check(seed, &clock);
    nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::None);
    match maxtokens {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("max_tokens_thinking {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    nanocode::claude::sim::mutate(mutation.claude());
    let python_only = crate::pythononly::check(seed, &clock, mutation);
    nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::None);
    match python_only {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("python_only {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    nanocode::claude::sim::mutate(mutation.claude());
    let promptimage = crate::promptimage::check(seed);
    nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::None);
    match promptimage {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("prompt_image {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    if mutation == CarryMutation::ClaudeFoldedDateRefreshed {
        nanocode::claude::sim::mutate(mutation.claude());
    }
    if mutation == CarryMutation::CallBillingReplayed {
        nanocode_backend_codex::sim::mutate(mutation.codex());
    }
    let gatetools = crate::gatetools::check(seed);
    nanocode_backend_codex::sim::mutate(nanocode_backend_codex::sim::Mutation::None);
    nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::None);
    match gatetools {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("gate_tools {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    match crate::gatetable::check(seed) {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("gate_table {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    stats.cases += 1;
    nanocode::claude::sim::mutate(mutation.claude());
    nanocode_backend_codex::sim::mutate(mutation.codex());
    nanocode_gates::sim::mutate(mutation.gates());
    stats.cases += 1;
    match refused::check(seed) {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("gate_retry {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    let gatecancel = crate::gatecancel::check(seed);
    nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::None);
    nanocode_backend_codex::sim::mutate(nanocode_backend_codex::sim::Mutation::None);
    nanocode_gates::sim::mutate(nanocode_gates::sim::Mutation::None);
    match gatecancel {
        Ok(calls) => {
            stats.model_calls += calls;
            digest = fnv(digest, format!("gate_cancel {calls}").as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    Outcome {
        digest,
        stats,
        wrong: (!wrong.is_empty()).then(|| wrong.join(" | ")),
    }
}

pub fn judge(
    seed: u64,
    mutation: CarryMutation,
    twice: bool,
    verbose: bool,
    totals: &mut CarryStats,
) -> Option<String> {
    let first = simulate(seed, mutation);
    totals.add(&first.stats);
    if verbose {
        println!("seed {seed} digest {:016x} {:?}", first.digest, first.stats);
    }
    if first.wrong.is_some() || !twice {
        return first.wrong;
    }
    let second = simulate(seed, mutation);
    (second.digest != first.digest || second.wrong.is_some()).then(|| {
        format!(
            "nondeterminism: digest {:016x} then {:016x}",
            first.digest, second.digest
        )
    })
}

pub fn replay(seed: u64, mutation: CarryMutation, gatelog: bool) -> String {
    let mut command = format!("nanocode-sim --scenario steer_carry --seed {seed}");
    if gatelog {
        command.push_str(" --policy gatelog");
    }
    if nanocode_gatelog::formats::codex_turns_written() {
        command.push_str(" --codex-turns");
    }
    if mutation != CarryMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: CarryMutation,
    totals: &CarryStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=steer_carry mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        CarryMutation::None if failed == 0 => ExitCode::SUCCESS,
        CarryMutation::None => ExitCode::FAILURE,
        _ if failed > 0 => {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            ExitCode::SUCCESS
        }
        _ => {
            println!("MUTATION {} NOT caught", mutation.name());
            ExitCode::FAILURE
        }
    }
}
