mod antigravity;
mod claude;
mod codex;
mod pi;
mod runtime;

use std::{ops::Range, process::ExitCode};

use nanocode::AgentEvents;
use nanocode_types_core::events::{
    AgentEvent, AgentEventData, AgentEventKind, ContextEvent, ModelCallContextWindow,
};

use crate::rng::FNV_OFFSET;
pub(crate) use claude::{check_image_elision_spliced, check_tool_media};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptCacheMutation {
    #[default]
    None,
    ModelCallContextWindowDropped,
    GatesCompactionContextNoticeDropped,
    GatelogReplyCancelLosesThinking,
    ToolHostNestedToolsUnsorted,
    ToolHostDirectToolsUnsorted,
    ToolHostCodeModePinsSkipped,
    ToolHostDirectFallbackDisabled,
    ToolHostPromptFileOmitted,
    ToolHostPythonOnlyIgnored,
    ToolHostPythonOnlyDropsMcp,
    ToolHostPythonOnlyKeepsBudget,
    CodeModeExecDescPlatformDrift,
    SubagentsIdBeforePreamble,
    ClaudeFoldedCacheTtlDropped,
    ClaudeOutputLimitUnrecorded,
    ClaudeSplicedLatestLimits,
    ClaudeFoldedRequestedAtDropped,
    ClaudeFoldedPrefixDropped,
    ClaudeFoldedDateStrictTtlMatch,
    ClaudeBuildMismatchDropsPrefix,
    ClaudeDynamicToolsMutateTemplate,
    ClaudeCodeOnlyRebindMutatesTemplate,
    ClaudeForkDropsOneHourCache,
    ClaudeInterruptedResultDropped,
    ClaudeEarlyRoundNotice,
    ClaudeMessageThreadNotRestored,
    ClaudeTurnThinkingStrippedByMidTurnUser,
    ClaudeOpenAiIndexShiftedMessageId,
    ClaudeOpenAiForkChangesCacheKey,
    ClaudeCompactionDropsEffortUpdates,
    ClaudeCompactionLowersTopLevelEffort,
    ClaudeSystemNoteStopsAtEffortUpdate,
    ClaudeAppendedSystemNoteStopsAtEffortUpdate,
    ClaudeCompactionDropsSteer,
    ClaudeCompactionAcknowledgesSteerEarly,
    ClaudeCompactionRewritesCachedMedia,
    ClaudeCompactionDropsInstructions,
    ClaudePostCompactContextDropped,
    ClaudePostCompactContextBeforeRetained,
    ClaudeCompactionPrependsResume,
    ClaudeToolSchemaKeysUncanonicalized,
    ClaudeBlobImageSizeUsesUrlLen,
    ClaudeEvictUnseenImages,
    ClaudeApiImageBudgetIgnored,
    ClaudeSubscriptionDropsDefaultOneHourCache,
    ClaudeImageElisionMidTurnSteerMovesBoundary,
    ClaudeImageElisionIncludesRequestOnly,
    ClaudeImageElisionBlocksNoticeTurnStart,
    ClaudeImageElisionDropsFloor,
    ClaudeImageElisionFloorStaysOnFinishedTurn,
    ClaudeImageElisionFloorSingleTurnOnly,
    ClaudeImageElisionRebuildsEveryRequest,
    ClaudeImageElisionElidesUserImages,
    ClaudeImageElisionOffStillElides,
    ClaudeImageElisionCountsElidedMedia,
    ClaudeImageElisionUsesIndexLookup,
    ClaudeImageElisionPlanLoadsAll,
    ClaudeImageElisionClaimsSeen,
    CodexPromptCacheRetentionDropped,
    CodexPromptCacheTtlDropped,
    CodexReasoningSummaryDropped,
    CodexReasoningSummaryPartIdDropped,
    CodexUnsortedToolSchemaKeys,
    CodexResumedDeltaCleared,
    CodexFactsSessionIdUnrestored,
    CodexResumedContinuationPolicyUnseeded,
    CodexContinuationRestoredAfterImageRewrite,
    CodexTailSpliceDiscontinues,
    CodexStalePythonSchema,
    CodexLegacyRestoreSplicesLiveTools,
    CodexChatCompactionRewritesSystem,
    CodexChatDropsPromptCacheKey,
    CodexAnthropicSingleMessageBreakpoint,
    CodexChildInheritsParentSessionCacheKey,
    CodexStoredWsRenewalDropsContinuation,
    CodexRecoveryIgnoresRetryHints,
    CodexToolFileOmitted,
    CodexInputFileUngated,
    CodexAnthropicFileDropped,
    CodexFileEstimatedByLength,
    CodexRetainedFileUncharged,
    CodexNestedPdfHidden,
    CodexInterruptedResultDropped,
    CodexSpliceKeepsRound,
    CodexStoppedTurnInterrupted,
    CodexStoredImageSizeUsesUrlLen,
    CodexReportedModelDropped,
    CodexCompactionUsageDropped,
    CodexPreCompactionSnapshotStale,
    CodexPostCompactionContextDropped,
    AgyResumeRebuildsPrefix,
    AgyForkPrefixDiverges,
    AgySubscriptionSessionConstant,
    AgyToolsOrderShuffled,
    AgyClearingMediaEstimateDiverges,
    AgyRawThoughtsEchoed,
    AgyGeminiApiSessionIdOmitted,
    AgyVertexConversationLabelOmitted,
    AgyGatewayTrajectorySourceOmitted,
    PiResumeRebuildsPrefix,
    PiGoogleAliasStripsThoughtSignature,
    PiResumeDropsOneHourCache,
    PiSubagentPromotesOneHourCache,
    PiOpenAiRetentionMissing,
    PiOpenAiAssistantIdShifts,
    PiToolOrderShuffled,
    PiResumeDropsThinking,
    PiResumeDropsDeveloperMessage,
    PiShortRetentionEmitsLongCache,
    PiSubscriptionUsesTopLevelInstructions,
    PiOpenAiFunctionCallOmitsStatus,
    PiGoogleRawThoughtsEchoed,
    PiGoogleSessionIdOmitted,
    PiPromptFileDropped,
    PiToolFileDropped,
    PiGemmaFileSent,
    PiGemmaFileEstimated,
    PiFileEstimatedByLength,
    PiReportedModelDropped,
}

impl PromptCacheMutation {
    pub const ALL: &'static [Self] = &[
        Self::ModelCallContextWindowDropped,
        Self::GatesCompactionContextNoticeDropped,
        Self::GatelogReplyCancelLosesThinking,
        Self::ToolHostNestedToolsUnsorted,
        Self::ToolHostDirectToolsUnsorted,
        Self::ToolHostCodeModePinsSkipped,
        Self::ToolHostDirectFallbackDisabled,
        Self::ToolHostPromptFileOmitted,
        Self::ToolHostPythonOnlyIgnored,
        Self::ToolHostPythonOnlyDropsMcp,
        Self::ToolHostPythonOnlyKeepsBudget,
        Self::CodeModeExecDescPlatformDrift,
        Self::SubagentsIdBeforePreamble,
        Self::ClaudeFoldedCacheTtlDropped,
        Self::ClaudeOutputLimitUnrecorded,
        Self::ClaudeSplicedLatestLimits,
        Self::ClaudeFoldedRequestedAtDropped,
        Self::ClaudeFoldedPrefixDropped,
        Self::ClaudeFoldedDateStrictTtlMatch,
        Self::ClaudeBuildMismatchDropsPrefix,
        Self::ClaudeDynamicToolsMutateTemplate,
        Self::ClaudeCodeOnlyRebindMutatesTemplate,
        Self::ClaudeForkDropsOneHourCache,
        Self::ClaudeInterruptedResultDropped,
        Self::ClaudeEarlyRoundNotice,
        Self::ClaudeMessageThreadNotRestored,
        Self::ClaudeTurnThinkingStrippedByMidTurnUser,
        Self::ClaudeOpenAiIndexShiftedMessageId,
        Self::ClaudeOpenAiForkChangesCacheKey,
        Self::ClaudeCompactionDropsEffortUpdates,
        Self::ClaudeCompactionLowersTopLevelEffort,
        Self::ClaudeSystemNoteStopsAtEffortUpdate,
        Self::ClaudeAppendedSystemNoteStopsAtEffortUpdate,
        Self::ClaudeCompactionDropsSteer,
        Self::ClaudeCompactionAcknowledgesSteerEarly,
        Self::ClaudeCompactionRewritesCachedMedia,
        Self::ClaudeCompactionDropsInstructions,
        Self::ClaudePostCompactContextDropped,
        Self::ClaudePostCompactContextBeforeRetained,
        Self::ClaudeCompactionPrependsResume,
        Self::ClaudeToolSchemaKeysUncanonicalized,
        Self::ClaudeBlobImageSizeUsesUrlLen,
        Self::ClaudeEvictUnseenImages,
        Self::ClaudeApiImageBudgetIgnored,
        Self::ClaudeSubscriptionDropsDefaultOneHourCache,
        Self::ClaudeImageElisionMidTurnSteerMovesBoundary,
        Self::ClaudeImageElisionIncludesRequestOnly,
        Self::ClaudeImageElisionBlocksNoticeTurnStart,
        Self::ClaudeImageElisionDropsFloor,
        Self::ClaudeImageElisionFloorStaysOnFinishedTurn,
        Self::ClaudeImageElisionFloorSingleTurnOnly,
        Self::ClaudeImageElisionRebuildsEveryRequest,
        Self::ClaudeImageElisionElidesUserImages,
        Self::ClaudeImageElisionOffStillElides,
        Self::ClaudeImageElisionCountsElidedMedia,
        Self::ClaudeImageElisionUsesIndexLookup,
        Self::ClaudeImageElisionPlanLoadsAll,
        Self::ClaudeImageElisionClaimsSeen,
        Self::CodexPromptCacheRetentionDropped,
        Self::CodexPromptCacheTtlDropped,
        Self::CodexReasoningSummaryDropped,
        Self::CodexReasoningSummaryPartIdDropped,
        Self::CodexUnsortedToolSchemaKeys,
        Self::CodexResumedDeltaCleared,
        Self::CodexFactsSessionIdUnrestored,
        Self::CodexResumedContinuationPolicyUnseeded,
        Self::CodexContinuationRestoredAfterImageRewrite,
        Self::CodexTailSpliceDiscontinues,
        Self::CodexStalePythonSchema,
        Self::CodexLegacyRestoreSplicesLiveTools,
        Self::CodexChatCompactionRewritesSystem,
        Self::CodexChatDropsPromptCacheKey,
        Self::CodexAnthropicSingleMessageBreakpoint,
        Self::CodexChildInheritsParentSessionCacheKey,
        Self::CodexStoredWsRenewalDropsContinuation,
        Self::CodexRecoveryIgnoresRetryHints,
        Self::CodexToolFileOmitted,
        Self::CodexInputFileUngated,
        Self::CodexAnthropicFileDropped,
        Self::CodexFileEstimatedByLength,
        Self::CodexRetainedFileUncharged,
        Self::CodexNestedPdfHidden,
        Self::CodexInterruptedResultDropped,
        Self::CodexSpliceKeepsRound,
        Self::CodexStoppedTurnInterrupted,
        Self::CodexStoredImageSizeUsesUrlLen,
        Self::CodexReportedModelDropped,
        Self::CodexCompactionUsageDropped,
        Self::CodexPreCompactionSnapshotStale,
        Self::CodexPostCompactionContextDropped,
        Self::AgyResumeRebuildsPrefix,
        Self::AgyForkPrefixDiverges,
        Self::AgySubscriptionSessionConstant,
        Self::AgyToolsOrderShuffled,
        Self::AgyClearingMediaEstimateDiverges,
        Self::AgyRawThoughtsEchoed,
        Self::AgyGeminiApiSessionIdOmitted,
        Self::AgyVertexConversationLabelOmitted,
        Self::AgyGatewayTrajectorySourceOmitted,
        Self::PiResumeRebuildsPrefix,
        Self::PiGoogleAliasStripsThoughtSignature,
        Self::PiResumeDropsOneHourCache,
        Self::PiSubagentPromotesOneHourCache,
        Self::PiOpenAiRetentionMissing,
        Self::PiOpenAiAssistantIdShifts,
        Self::PiToolOrderShuffled,
        Self::PiResumeDropsThinking,
        Self::PiResumeDropsDeveloperMessage,
        Self::PiShortRetentionEmitsLongCache,
        Self::PiSubscriptionUsesTopLevelInstructions,
        Self::PiOpenAiFunctionCallOmitsStatus,
        Self::PiGoogleRawThoughtsEchoed,
        Self::PiGoogleSessionIdOmitted,
        Self::PiPromptFileDropped,
        Self::PiToolFileDropped,
        Self::PiGemmaFileSent,
        Self::PiGemmaFileEstimated,
        Self::PiFileEstimatedByLength,
        Self::PiReportedModelDropped,
    ];

    pub fn parse(name: &str) -> Option<Self> {
        if name == "none" {
            return Some(Self::None);
        }
        Self::ALL.iter().copied().find(|m| m.name() == name)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ModelCallContextWindowDropped => "model_call_context_window_dropped",
            Self::GatesCompactionContextNoticeDropped => "gates_compaction_context_notice_dropped",
            Self::GatelogReplyCancelLosesThinking => "gatelog_reply_cancel_loses_thinking",
            Self::ToolHostNestedToolsUnsorted => "tool_host_nested_tools_unsorted",
            Self::ToolHostDirectToolsUnsorted => "tool_host_direct_tools_unsorted",
            Self::ToolHostCodeModePinsSkipped => "tool_host_code_mode_pins_skipped",
            Self::ToolHostDirectFallbackDisabled => "tool_host_direct_fallback_disabled",
            Self::ToolHostPromptFileOmitted => "tool_host_prompt_file_omitted",
            Self::ToolHostPythonOnlyIgnored => "tool_host_python_only_ignored",
            Self::ToolHostPythonOnlyDropsMcp => "tool_host_python_only_drops_mcp",
            Self::ToolHostPythonOnlyKeepsBudget => "tool_host_python_only_keeps_budget",
            Self::CodeModeExecDescPlatformDrift => "code_mode_exec_desc_platform_drift",
            Self::SubagentsIdBeforePreamble => "subagents_id_before_preamble",
            Self::ClaudeFoldedCacheTtlDropped => "claude_folded_cache_ttl_dropped",
            Self::ClaudeOutputLimitUnrecorded => "claude_output_limit_unrecorded",
            Self::ClaudeSplicedLatestLimits => "claude_spliced_latest_limits",
            Self::ClaudeFoldedRequestedAtDropped => "claude_folded_requested_at_dropped",
            Self::ClaudeFoldedPrefixDropped => "claude_folded_prefix_dropped",
            Self::ClaudeFoldedDateStrictTtlMatch => "claude_folded_date_strict_ttl_match",
            Self::ClaudeBuildMismatchDropsPrefix => "claude_build_mismatch_drops_prefix",
            Self::ClaudeDynamicToolsMutateTemplate => "claude_dynamic_tools_mutate_template",
            Self::ClaudeCodeOnlyRebindMutatesTemplate => "claude_code_only_rebind_mutates_template",
            Self::ClaudeForkDropsOneHourCache => "claude_fork_drops_one_hour_cache",
            Self::ClaudeInterruptedResultDropped => "claude_interrupted_result_dropped",
            Self::ClaudeEarlyRoundNotice => "claude_early_round_notice",
            Self::ClaudeMessageThreadNotRestored => "claude_message_thread_not_restored",
            Self::ClaudeTurnThinkingStrippedByMidTurnUser => {
                "claude_turn_thinking_stripped_by_mid_turn_user"
            }
            Self::ClaudeOpenAiIndexShiftedMessageId => "claude_openai_index_shifted_message_id",
            Self::ClaudeOpenAiForkChangesCacheKey => "claude_openai_fork_changes_cache_key",
            Self::ClaudeCompactionDropsEffortUpdates => "claude_compaction_drops_effort_updates",
            Self::ClaudeCompactionLowersTopLevelEffort => {
                "claude_compaction_lowers_top_level_effort"
            }
            Self::ClaudeSystemNoteStopsAtEffortUpdate => {
                "claude_system_note_stops_at_effort_update"
            }
            Self::ClaudeAppendedSystemNoteStopsAtEffortUpdate => {
                "claude_appended_system_note_stops_at_effort_update"
            }
            Self::ClaudeCompactionDropsSteer => "claude_compaction_drops_steer",
            Self::ClaudeCompactionAcknowledgesSteerEarly => {
                "claude_compaction_acknowledges_steer_early"
            }
            Self::ClaudeCompactionRewritesCachedMedia => "claude_compaction_rewrites_cached_media",
            Self::ClaudeCompactionDropsInstructions => "claude_compaction_drops_instructions",
            Self::ClaudePostCompactContextDropped => "claude_post_compact_context_dropped",
            Self::ClaudePostCompactContextBeforeRetained => {
                "claude_post_compact_context_before_retained"
            }
            Self::ClaudeCompactionPrependsResume => "claude_compaction_prepends_resume",
            Self::ClaudeToolSchemaKeysUncanonicalized => "claude_tool_schema_keys_uncanonicalized",
            Self::ClaudeBlobImageSizeUsesUrlLen => "claude_blob_image_size_uses_url_len",
            Self::ClaudeEvictUnseenImages => "claude_evict_unseen_images",
            Self::ClaudeApiImageBudgetIgnored => "claude_api_image_budget_ignored",
            Self::ClaudeSubscriptionDropsDefaultOneHourCache => {
                "claude_subscription_drops_default_one_hour_cache"
            }
            Self::ClaudeImageElisionMidTurnSteerMovesBoundary => {
                "claude_image_elision_mid_turn_steer_moves_boundary"
            }
            Self::ClaudeImageElisionIncludesRequestOnly => {
                "claude_image_elision_includes_request_only"
            }
            Self::ClaudeImageElisionBlocksNoticeTurnStart => {
                "claude_image_elision_blocks_notice_turn_start"
            }
            Self::ClaudeImageElisionDropsFloor => "claude_image_elision_drops_floor",
            Self::ClaudeImageElisionFloorStaysOnFinishedTurn => {
                "claude_image_elision_floor_stays_on_finished_turn"
            }
            Self::ClaudeImageElisionFloorSingleTurnOnly => {
                "claude_image_elision_floor_single_turn_only"
            }
            Self::ClaudeImageElisionRebuildsEveryRequest => {
                "claude_image_elision_rebuilds_every_request"
            }
            Self::ClaudeImageElisionElidesUserImages => "claude_image_elision_elides_user_images",
            Self::ClaudeImageElisionOffStillElides => "claude_image_elision_off_still_elides",
            Self::ClaudeImageElisionCountsElidedMedia => "claude_image_elision_counts_elided_media",
            Self::ClaudeImageElisionUsesIndexLookup => "claude_image_elision_uses_index_lookup",
            Self::ClaudeImageElisionPlanLoadsAll => "claude_image_elision_plan_loads_all",
            Self::ClaudeImageElisionClaimsSeen => "claude_image_elision_claims_seen",
            Self::CodexPromptCacheRetentionDropped => "codex_prompt_cache_retention_dropped",
            Self::CodexPromptCacheTtlDropped => "codex_prompt_cache_ttl_dropped",
            Self::CodexReasoningSummaryDropped => "codex_reasoning_summary_dropped",
            Self::CodexReasoningSummaryPartIdDropped => "codex_reasoning_summary_part_id_dropped",
            Self::CodexUnsortedToolSchemaKeys => "codex_unsorted_tool_schema_keys",
            Self::CodexResumedDeltaCleared => "codex_resumed_delta_cleared",
            Self::CodexFactsSessionIdUnrestored => "codex_facts_session_id_unrestored",
            Self::CodexResumedContinuationPolicyUnseeded => {
                "codex_resumed_continuation_policy_unseeded"
            }
            Self::CodexContinuationRestoredAfterImageRewrite => {
                "codex_continuation_restored_after_image_rewrite"
            }
            Self::CodexTailSpliceDiscontinues => "codex_tail_splice_discontinues",
            Self::CodexStalePythonSchema => "codex_stale_python_schema",
            Self::CodexLegacyRestoreSplicesLiveTools => "codex_legacy_restore_splices_live_tools",
            Self::CodexChatCompactionRewritesSystem => "codex_chat_compaction_rewrites_system",
            Self::CodexChatDropsPromptCacheKey => "codex_chat_drops_prompt_cache_key",
            Self::CodexAnthropicSingleMessageBreakpoint => {
                "codex_anthropic_single_message_breakpoint"
            }
            Self::CodexChildInheritsParentSessionCacheKey => {
                "codex_child_inherits_parent_session_cache_key"
            }
            Self::CodexStoredWsRenewalDropsContinuation => {
                "codex_stored_ws_renewal_drops_continuation"
            }
            Self::CodexRecoveryIgnoresRetryHints => "codex_recovery_ignores_retry_hints",
            Self::CodexToolFileOmitted => "codex_tool_file_omitted",
            Self::CodexInputFileUngated => "codex_input_file_ungated",
            Self::CodexAnthropicFileDropped => "codex_anthropic_file_dropped",
            Self::CodexFileEstimatedByLength => "codex_file_estimated_by_length",
            Self::CodexRetainedFileUncharged => "codex_retained_file_uncharged",
            Self::CodexNestedPdfHidden => "codex_nested_pdf_hidden",
            Self::CodexInterruptedResultDropped => "codex_interrupted_result_dropped",
            Self::CodexSpliceKeepsRound => "codex_splice_keeps_round",
            Self::CodexStoppedTurnInterrupted => "codex_stopped_turn_interrupted",
            Self::CodexStoredImageSizeUsesUrlLen => "codex_stored_image_size_uses_url_len",
            Self::CodexReportedModelDropped => "codex_reported_model_dropped",
            Self::CodexCompactionUsageDropped => "codex_compaction_usage_dropped",
            Self::CodexPreCompactionSnapshotStale => "codex_pre_compaction_snapshot_stale",
            Self::CodexPostCompactionContextDropped => "codex_post_compaction_context_dropped",
            Self::AgyResumeRebuildsPrefix => "agy_resume_rebuilds_prefix",
            Self::AgyForkPrefixDiverges => "agy_fork_prefix_diverges",
            Self::AgySubscriptionSessionConstant => "agy_subscription_session_constant",
            Self::AgyToolsOrderShuffled => "agy_tools_order_shuffled",
            Self::AgyClearingMediaEstimateDiverges => "agy_clearing_media_estimate_diverges",
            Self::AgyRawThoughtsEchoed => "agy_raw_thoughts_echoed",
            Self::AgyGeminiApiSessionIdOmitted => "agy_gemini_api_session_id_omitted",
            Self::AgyVertexConversationLabelOmitted => "agy_vertex_conversation_label_omitted",
            Self::AgyGatewayTrajectorySourceOmitted => "agy_gateway_trajectory_source_omitted",
            Self::PiResumeRebuildsPrefix => "pi_resume_rebuilds_prefix",
            Self::PiGoogleAliasStripsThoughtSignature => "pi_google_alias_strips_thought_signature",
            Self::PiResumeDropsOneHourCache => "pi_resume_drops_one_hour_cache",
            Self::PiSubagentPromotesOneHourCache => "pi_subagent_promotes_one_hour_cache",
            Self::PiOpenAiRetentionMissing => "pi_openai_retention_missing",
            Self::PiOpenAiAssistantIdShifts => "pi_openai_assistant_id_shifts",
            Self::PiToolOrderShuffled => "pi_tool_order_shuffled",
            Self::PiResumeDropsThinking => "pi_resume_drops_thinking",
            Self::PiResumeDropsDeveloperMessage => "pi_resume_drops_developer_message",
            Self::PiShortRetentionEmitsLongCache => "pi_short_retention_emits_long_cache",
            Self::PiSubscriptionUsesTopLevelInstructions => {
                "pi_subscription_uses_top_level_instructions"
            }
            Self::PiOpenAiFunctionCallOmitsStatus => "pi_openai_function_call_omits_status",
            Self::PiGoogleRawThoughtsEchoed => "pi_google_raw_thoughts_echoed",
            Self::PiGoogleSessionIdOmitted => "pi_google_session_id_omitted",
            Self::PiPromptFileDropped => "pi_prompt_file_dropped",
            Self::PiToolFileDropped => "pi_tool_file_dropped",
            Self::PiGemmaFileSent => "pi_gemma_file_sent",
            Self::PiGemmaFileEstimated => "pi_gemma_file_estimated",
            Self::PiFileEstimatedByLength => "pi_file_estimated_by_length",
            Self::PiReportedModelDropped => "pi_reported_model_dropped",
        }
    }

    pub fn activate(self) {
        Self::reset_all();
        match self {
            Self::None => {}
            Self::ModelCallContextWindowDropped => {
                nanocode_types_core::sim::mutate(
                    nanocode_types_core::sim::Mutation::ModelCallContextWindowDropped,
                );
            }
            Self::GatesCompactionContextNoticeDropped => {
                nanocode_gates::sim::mutate(
                    nanocode_gates::sim::Mutation::CompactionContextNoticeDropped,
                );
            }
            Self::GatelogReplyCancelLosesThinking => {
                nanocode_gatelog::sim::mutate(
                    nanocode_gatelog::sim::Mutation::ReplyCancelLosesThinking,
                );
            }
            Self::ToolHostNestedToolsUnsorted => {
                nanocode_tool_host::sim::mutate(
                    nanocode_tool_host::sim::Mutation::NestedToolsUnsorted,
                );
            }
            Self::ToolHostDirectToolsUnsorted => {
                nanocode_tool_host::sim::mutate(
                    nanocode_tool_host::sim::Mutation::DirectToolsUnsorted,
                );
            }
            Self::ToolHostDirectFallbackDisabled => {
                nanocode_tool_host::sim::mutate(
                    nanocode_tool_host::sim::Mutation::DirectFallbackDisabled,
                );
            }
            Self::ToolHostCodeModePinsSkipped => {
                nanocode_tool_host::sim::mutate(
                    nanocode_tool_host::sim::Mutation::CodeModePinsSkipped,
                );
            }
            Self::ToolHostPromptFileOmitted => {
                nanocode_tool_host::sim::mutate(
                    nanocode_tool_host::sim::Mutation::PromptFileOmitted,
                );
            }
            Self::ToolHostPythonOnlyIgnored => {
                nanocode_tool_host::sim::mutate(
                    nanocode_tool_host::sim::Mutation::PythonOnlyIgnored,
                );
            }
            Self::ToolHostPythonOnlyDropsMcp => {
                nanocode_tool_host::sim::mutate(
                    nanocode_tool_host::sim::Mutation::PythonOnlyDropsMcp,
                );
            }
            Self::ToolHostPythonOnlyKeepsBudget => {
                nanocode_tool_host::sim::mutate(
                    nanocode_tool_host::sim::Mutation::PythonOnlyKeepsBudget,
                );
            }
            Self::CodeModeExecDescPlatformDrift => {
                nanocode_code_mode::sim::mutate(
                    nanocode_code_mode::sim::Mutation::ExecDescPlatformDrift,
                );
            }
            Self::SubagentsIdBeforePreamble => {
                nanocode_subagents::sim::mutate(
                    nanocode_subagents::sim::Mutation::SubagentIdBeforePreamble,
                );
            }
            Self::ClaudeFoldedCacheTtlDropped => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::FoldedCacheTtlDropped,
                );
            }
            Self::ClaudeOutputLimitUnrecorded => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::OutputLimitUnrecorded,
                );
            }
            Self::ClaudeSplicedLatestLimits => {
                nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::SplicedLatestLimits);
            }
            Self::ClaudeFoldedRequestedAtDropped => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::FoldedRequestedAtDropped,
                );
            }
            Self::ClaudeFoldedPrefixDropped => {
                nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::FoldedPrefixDropped);
            }
            Self::ClaudeFoldedDateStrictTtlMatch => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::FoldedDateStrictTtlMatch,
                );
            }
            Self::ClaudeBuildMismatchDropsPrefix => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::BuildMismatchDropsPrefix,
                );
            }
            Self::ClaudeDynamicToolsMutateTemplate => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::DynamicToolsMutateTemplate,
                );
            }
            Self::ClaudeCodeOnlyRebindMutatesTemplate => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::CodeOnlyRebindMutatesTemplate,
                );
            }
            Self::ClaudeForkDropsOneHourCache => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ForkDropsOneHourCache,
                );
            }
            Self::ClaudeInterruptedResultDropped => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::InterruptedResultDropped,
                );
            }
            Self::ClaudeEarlyRoundNotice => {
                nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::EarlyRoundNotice);
            }
            Self::ClaudeMessageThreadNotRestored => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::MessageThreadNotRestored,
                );
            }
            Self::ClaudeTurnThinkingStrippedByMidTurnUser => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::TurnThinkingStrippedByMidTurnUser,
                );
            }
            Self::ClaudeOpenAiIndexShiftedMessageId => {
                nanocode_backend_claude_client::sim::mutate(
                    nanocode_backend_claude_client::sim::Mutation::OpenAiIndexShiftedMessageId,
                );
            }
            Self::ClaudeOpenAiForkChangesCacheKey => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::OpenAiForkChangesCacheKey,
                );
            }
            Self::ClaudeCompactionAcknowledgesSteerEarly => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::CompactionAcknowledgesSteerEarly,
                );
            }
            Self::ClaudeCompactionDropsSteer => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::CompactionDropsSteer,
                );
            }
            Self::ClaudeCompactionDropsEffortUpdates => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::CompactionDropsEffortUpdates,
                );
            }
            Self::ClaudeCompactionLowersTopLevelEffort => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::CompactionLowersTopLevelEffort,
                );
            }
            Self::ClaudeSystemNoteStopsAtEffortUpdate => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::SystemNoteStopsAtEffortUpdate,
                );
            }
            Self::ClaudeAppendedSystemNoteStopsAtEffortUpdate => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::AppendedSystemNoteStopsAtEffortUpdate,
                );
            }
            Self::ClaudeCompactionRewritesCachedMedia => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::CompactionRewritesCachedMedia,
                );
            }
            Self::ClaudeCompactionPrependsResume => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::CompactionPrependsResume,
                );
            }
            Self::ClaudeCompactionDropsInstructions => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::CompactionDropsInstructions,
                );
            }
            Self::ClaudePostCompactContextDropped => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::PostCompactContextDropped,
                );
            }
            Self::ClaudePostCompactContextBeforeRetained => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::PostCompactContextBeforeRetained,
                );
            }
            Self::ClaudeToolSchemaKeysUncanonicalized => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ToolSchemaKeysUncanonicalized,
                );
            }
            Self::ClaudeBlobImageSizeUsesUrlLen => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::BlobImageSizeUsesUrlLen,
                );
            }
            Self::ClaudeEvictUnseenImages => {
                nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::EvictUnseenImages);
            }
            Self::ClaudeApiImageBudgetIgnored => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ApiImageBudgetIgnored,
                );
            }
            Self::ClaudeSubscriptionDropsDefaultOneHourCache => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::SubscriptionDropsDefaultOneHourCache,
                );
            }
            Self::ClaudeImageElisionMidTurnSteerMovesBoundary => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionMidTurnSteerMovesBoundary,
                );
            }
            Self::ClaudeImageElisionIncludesRequestOnly => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionIncludesRequestOnly,
                );
            }
            Self::ClaudeImageElisionBlocksNoticeTurnStart => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionBlocksNoticeTurnStart,
                );
            }
            Self::ClaudeImageElisionDropsFloor => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionDropsFloor,
                );
            }
            Self::ClaudeImageElisionFloorStaysOnFinishedTurn => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionFloorStaysOnFinishedTurn,
                );
            }
            Self::ClaudeImageElisionFloorSingleTurnOnly => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionFloorSingleTurnOnly,
                );
            }
            Self::ClaudeImageElisionRebuildsEveryRequest => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionRebuildsEveryRequest,
                );
            }
            Self::ClaudeImageElisionElidesUserImages => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionElidesUserImages,
                );
            }
            Self::ClaudeImageElisionOffStillElides => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionOffStillElides,
                );
            }
            Self::ClaudeImageElisionCountsElidedMedia => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionCountsElidedMedia,
                );
            }
            Self::ClaudeImageElisionUsesIndexLookup => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionUsesIndexLookup,
                );
            }
            Self::ClaudeImageElisionPlanLoadsAll => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionPlanLoadsAll,
                );
            }
            Self::ClaudeImageElisionClaimsSeen => {
                nanocode::claude::sim::mutate(
                    nanocode::claude::sim::Mutation::ImageElisionClaimsSeen,
                );
            }
            Self::CodexPromptCacheRetentionDropped => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::PromptCacheRetentionDropped,
                );
            }
            Self::CodexPromptCacheTtlDropped => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::PromptCacheTtlDropped,
                );
            }
            Self::CodexReasoningSummaryDropped => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::ReasoningSummaryDropped,
                );
            }
            Self::CodexReasoningSummaryPartIdDropped => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::ReasoningSummaryPartIdDropped,
                );
            }
            Self::CodexUnsortedToolSchemaKeys => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::UnsortedToolSchemaKeys,
                );
            }
            Self::CodexResumedDeltaCleared => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::UnsentDeltaCleared,
                );
            }
            Self::CodexFactsSessionIdUnrestored => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::FactsSessionIdUnrestored,
                );
            }
            Self::CodexResumedContinuationPolicyUnseeded => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::ResumedContinuationPolicyUnseeded,
                );
            }
            Self::CodexContinuationRestoredAfterImageRewrite => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::ContinuationRestoredAfterImageRewrite,
                );
            }
            Self::CodexTailSpliceDiscontinues => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::TailSpliceDiscontinues,
                );
            }
            Self::CodexStalePythonSchema => nanocode_backend_codex::sim::mutate(
                nanocode_backend_codex::sim::Mutation::SettingsChangeKeepsPin,
            ),
            Self::CodexLegacyRestoreSplicesLiveTools => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::LegacyRestoreSplicesLiveTools,
                );
            }
            Self::CodexChatCompactionRewritesSystem => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::ChatCompactionRewritesSystem,
                );
            }
            Self::CodexChatDropsPromptCacheKey => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::ChatDropsPromptCacheKey,
                );
            }
            Self::CodexAnthropicSingleMessageBreakpoint => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::AnthropicSingleMessageBreakpoint,
                );
            }
            Self::CodexChildInheritsParentSessionCacheKey => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::ChildInheritsParentSessionCacheKey,
                );
            }
            Self::CodexStoredWsRenewalDropsContinuation => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::StoredWsRenewalDropsContinuation,
                );
            }
            Self::CodexRecoveryIgnoresRetryHints => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::RecoveryIgnoresRetryHints,
                );
            }
            Self::CodexToolFileOmitted => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::ToolFileOmitted,
                );
            }
            Self::CodexInputFileUngated => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::InputFileUngated,
                );
            }
            Self::CodexAnthropicFileDropped => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::AnthropicFileDropped,
                );
            }
            Self::CodexFileEstimatedByLength => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::FileEstimatedByLength,
                );
            }
            Self::CodexRetainedFileUncharged => {
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::RetainedFileUncharged,
                );
            }
            Self::CodexInterruptedResultDropped => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::InterruptedResultDropped,
                );
            }
            Self::CodexSpliceKeepsRound => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::SpliceKeepsRound,
                );
            }
            Self::CodexStoredImageSizeUsesUrlLen => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::StoredImageSizeUsesUrlLen,
                );
            }
            Self::CodexStoppedTurnInterrupted => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::StoppedTurnInterrupted,
                );
            }
            Self::CodexNestedPdfHidden => {
                nanocode_backend_codex_tools::sim::mutate(
                    nanocode_backend_codex_tools::sim::Mutation::NestedPdfHidden,
                );
            }
            Self::CodexReportedModelDropped => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::ReportedModelDropped,
                );
            }
            Self::CodexPreCompactionSnapshotStale => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::PreCompactionSnapshotStale,
                );
            }
            Self::CodexPostCompactionContextDropped => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::PostCompactionContextDropped,
                );
            }
            Self::CodexCompactionUsageDropped => {
                nanocode_backend_codex::sim::mutate(
                    nanocode_backend_codex::sim::Mutation::CompactionUsageDropped,
                );
            }
            Self::AgyResumeRebuildsPrefix => {
                nanocode_backend_antigravity::sim::mutate(
                    nanocode_backend_antigravity::sim::Mutation::ResumeRebuildsPrefix,
                );
            }
            Self::AgyForkPrefixDiverges => {
                nanocode_backend_antigravity::sim::mutate(
                    nanocode_backend_antigravity::sim::Mutation::ForkPrefixDiverges,
                );
            }
            Self::AgySubscriptionSessionConstant => {
                nanocode_backend_antigravity_client::sim::mutate(
                    nanocode_backend_antigravity_client::sim::Mutation::SubscriptionSessionConstant,
                );
            }
            Self::AgyToolsOrderShuffled => {
                nanocode_backend_antigravity::sim::mutate(
                    nanocode_backend_antigravity::sim::Mutation::ToolsOrderShuffled,
                );
            }
            Self::AgyClearingMediaEstimateDiverges => {
                nanocode_backend_antigravity::sim::mutate(
                    nanocode_backend_antigravity::sim::Mutation::ClearingMediaEstimateDiverges,
                );
            }
            Self::AgyRawThoughtsEchoed => {
                nanocode_backend_antigravity::sim::mutate(
                    nanocode_backend_antigravity::sim::Mutation::RawThoughtsEchoed,
                );
            }
            Self::AgyGeminiApiSessionIdOmitted => {
                nanocode_backend_antigravity_client::sim::mutate(
                    nanocode_backend_antigravity_client::sim::Mutation::GeminiApiSessionIdOmitted,
                );
            }
            Self::AgyVertexConversationLabelOmitted => {
                nanocode_backend_antigravity::sim::mutate(
                    nanocode_backend_antigravity::sim::Mutation::VertexConversationLabelOmitted,
                );
            }
            Self::AgyGatewayTrajectorySourceOmitted => {
                nanocode_backend_antigravity::sim::mutate(
                    nanocode_backend_antigravity::sim::Mutation::GatewayTrajectorySourceOmitted,
                );
            }
            Self::PiResumeRebuildsPrefix => {
                nanocode_backend_pi::sim::mutate(
                    nanocode_backend_pi::sim::Mutation::ResumeRebuildsPrefix,
                );
            }
            Self::PiGoogleAliasStripsThoughtSignature => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::GoogleAliasStripsThoughtSignature,
                );
            }
            Self::PiResumeDropsOneHourCache => {
                nanocode_backend_pi::sim::mutate(
                    nanocode_backend_pi::sim::Mutation::ResumeDropsOneHourCache,
                );
            }
            Self::PiSubagentPromotesOneHourCache => {
                nanocode_backend_pi::sim::mutate(
                    nanocode_backend_pi::sim::Mutation::SubagentPromotesOneHourCache,
                );
            }
            Self::PiOpenAiRetentionMissing => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::OpenAiRetentionMissing,
                );
            }
            Self::PiOpenAiAssistantIdShifts => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::OpenAiAssistantIdShifts,
                );
            }
            Self::PiToolOrderShuffled => {
                nanocode_backend_pi::sim::mutate(
                    nanocode_backend_pi::sim::Mutation::ToolOrderShuffled,
                );
            }
            Self::PiResumeDropsThinking => {
                nanocode_backend_pi::sim::mutate(
                    nanocode_backend_pi::sim::Mutation::ResumeDropsThinking,
                );
            }
            Self::PiResumeDropsDeveloperMessage => {
                nanocode_backend_pi::sim::mutate(
                    nanocode_backend_pi::sim::Mutation::ResumeDropsDeveloperMessage,
                );
            }
            Self::PiShortRetentionEmitsLongCache => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::ShortRetentionEmitsLongCache,
                );
            }
            Self::PiSubscriptionUsesTopLevelInstructions => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::SubscriptionUsesTopLevelInstructions,
                );
            }
            Self::PiOpenAiFunctionCallOmitsStatus => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::OpenAiFunctionCallOmitsStatus,
                );
            }
            Self::PiGoogleRawThoughtsEchoed => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::GoogleRawThoughtsEchoed,
                );
            }
            Self::PiGoogleSessionIdOmitted => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::GoogleSessionIdOmitted,
                );
            }
            Self::PiPromptFileDropped => {
                nanocode_backend_pi::sim::mutate(
                    nanocode_backend_pi::sim::Mutation::PromptFileDropped,
                );
            }
            Self::PiToolFileDropped => {
                nanocode_backend_pi::sim::mutate(
                    nanocode_backend_pi::sim::Mutation::ToolFileDropped,
                );
            }
            Self::PiGemmaFileSent => {
                nanocode_model_wire::sim::mutate(nanocode_model_wire::sim::Mutation::GemmaFileSent);
            }
            Self::PiGemmaFileEstimated => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::GemmaFileEstimated,
                );
            }
            Self::PiFileEstimatedByLength => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::FileEstimatedByLength,
                );
            }
            Self::PiReportedModelDropped => {
                nanocode_model_wire::sim::mutate(
                    nanocode_model_wire::sim::Mutation::ReportedModelDropped,
                );
            }
        }
    }

    pub fn reset_all() {
        nanocode_types_core::sim::mutate(nanocode_types_core::sim::Mutation::None);
        nanocode_gates::sim::mutate(nanocode_gates::sim::Mutation::None);
        nanocode_gatelog::sim::mutate(nanocode_gatelog::sim::Mutation::None);
        nanocode_tool_host::sim::mutate(nanocode_tool_host::sim::Mutation::None);
        nanocode_code_mode::sim::mutate(nanocode_code_mode::sim::Mutation::None);
        nanocode_subagents::sim::mutate(nanocode_subagents::sim::Mutation::None);
        nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::None);
        nanocode_backend_claude_client::sim::mutate(
            nanocode_backend_claude_client::sim::Mutation::None,
        );
        nanocode_backend_codex::sim::mutate(nanocode_backend_codex::sim::Mutation::None);
        nanocode_backend_codex::client::sim::mutate(
            nanocode_backend_codex::client::sim::Mutation::None,
        );
        nanocode_backend_antigravity::sim::mutate(
            nanocode_backend_antigravity::sim::Mutation::None,
        );
        nanocode_backend_antigravity_client::sim::mutate(
            nanocode_backend_antigravity_client::sim::Mutation::None,
        );
        nanocode_backend_pi::sim::mutate(nanocode_backend_pi::sim::Mutation::None);
        nanocode_model_wire::sim::mutate(nanocode_model_wire::sim::Mutation::None);
    }
}

fn check_context_windows(
    mut events: AgentEvents,
    tokens: u64,
    threshold: u64,
    calls: u32,
) -> Result<(), String> {
    let window = ModelCallContextWindow {
        tokens,
        auto_compact_token_limit: Some(threshold),
    };
    let mut starts = 0;
    while let Some(event) = events.try_recv() {
        let actual = event
            .model_call_context_window()
            .map_err(|error| format!("decode call context window: {error}"))?;
        let started = event.kind == AgentEventKind::ModelCallStarted;
        if actual != started.then_some(window) {
            return Err(format!(
                "model_call_context_window_dropped: {:?} reported {actual:?}, window {window:?}",
                event.kind
            ));
        }
        starts += u32::from(started);
    }
    if starts != calls {
        return Err(format!("expected {calls} generation calls, found {starts}"));
    }
    Ok(())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptCacheStats {
    pub runtime_checks: u64,
    pub claude_checks: u64,
    pub codex_checks: u64,
    pub antigravity_checks: u64,
    pub pi_checks: u64,
    pub cache_hits: u64,
    pub cold_resumes: u64,
    pub midnight_rollovers: u64,
    pub compactions: u64,
}

impl PromptCacheStats {
    pub fn merge(&mut self, other: &Self) {
        self.runtime_checks += other.runtime_checks;
        self.claude_checks += other.claude_checks;
        self.codex_checks += other.codex_checks;
        self.antigravity_checks += other.antigravity_checks;
        self.pi_checks += other.pi_checks;
        self.cache_hits += other.cache_hits;
        self.cold_resumes += other.cold_resumes;
        self.midnight_rollovers += other.midnight_rollovers;
        self.compactions += other.compactions;
    }
}

pub(crate) struct CompactionTokens {
    pub input: u64,
    pub cached: u64,
    pub cache_write: u64,
    pub output: u64,
}

pub(crate) fn check_rejected_compaction_usage(
    label: &str,
    events: &[AgentEvent],
    expected: &CompactionTokens,
) -> Result<(), String> {
    let mut receipts = Vec::new();
    for event in events {
        if let Ok(AgentEventData::Context(ContextEvent::TicketSettled(settled))) = event.data() {
            receipts.push(settled.status.clone());
        }
    }
    if receipts != ["failed"] {
        return Err(format!(
            "{label}: a rejected manual compaction ended with {receipts:?}, not one failed receipt with its usage"
        ));
    }
    check_compaction_usage(label, events, expected)
}

pub(crate) fn check_compaction_usage(
    label: &str,
    events: &[AgentEvent],
    expected: &CompactionTokens,
) -> Result<(), String> {
    let mut usages = Vec::new();
    for event in events
        .iter()
        .filter(|event| event.kind == AgentEventKind::CompactionSettled)
    {
        let data = event.data().map_err(|error| {
            format!(
                "{label}: {:?} payload does not decode: {error}: {}",
                event.kind,
                event.payload.get()
            )
        })?;
        if let AgentEventData::Context(ContextEvent::TicketSettled(settled)) = data {
            let usage = &settled.usage["exact"];
            let count = |key: &str| usage[key].as_u64();
            usages.push((|| {
                Some((
                    count("input_tokens")?,
                    count("cached_input_tokens")?,
                    count("cache_write_input_tokens")?,
                    count("output_tokens")?,
                    count("total_tokens")?,
                ))
            })());
        }
    }
    let [Some(reported)] = usages.as_slice() else {
        return Err(format!(
            "{label}: expected one compaction with usage, got {usages:?}"
        ));
    };
    let wanted = (
        expected.input,
        expected.cached,
        expected.cache_write,
        expected.output,
        expected.input + expected.output,
    );
    if *reported != wanted {
        return Err(format!(
            "{label}: compaction usage (input, cached, cache_write, output, total) = {reported:?}, expected {wanted:?} in the model-call shape"
        ));
    }
    Ok(())
}

pub fn run(seed: u64, mutation: PromptCacheMutation) -> (Result<u64, String>, PromptCacheStats) {
    let mut stats = PromptCacheStats::default();
    let mut digest = FNV_OFFSET ^ seed;
    mutation.activate();
    let result = (|| -> Result<u64, String> {
        runtime::run(seed, mutation, &mut stats, &mut digest)?;
        claude::run(seed, mutation, &mut stats, &mut digest)?;
        codex::run(seed, mutation, &mut stats, &mut digest)?;
        antigravity::run(seed, mutation, &mut stats, &mut digest)?;
        pi::run(seed, mutation, &mut stats, &mut digest)?;
        Ok(digest)
    })();
    PromptCacheMutation::reset_all();
    (result, stats)
}

pub fn replay(seed: u64, mutation: PromptCacheMutation) -> String {
    let mut command = format!("nanocode-sim --scenario prompt_cache --seed {seed}");
    if mutation != PromptCacheMutation::None {
        command.push_str(&format!(" --mutation {}", mutation.name()));
    }
    command
}

pub fn judge(
    seed: u64,
    mutation: PromptCacheMutation,
    twice: bool,
    verbose: bool,
    totals: &mut PromptCacheStats,
) -> Option<String> {
    let (result, stats) = run(seed, mutation);
    totals.merge(&stats);
    match result {
        Ok(digest) => {
            if verbose {
                println!("seed {seed} digest {digest:016x} prompt_cache stats={stats:?}");
            }
            if !twice {
                return None;
            }
            match run(seed, mutation) {
                (Ok(second_digest), _) if second_digest == digest => None,
                (Ok(second_digest), _) => Some(format!(
                    "prompt_cache :: nondeterminism: digest {digest:016x} then {second_digest:016x}"
                )),
                (Err(reason), _) => Some(format!("prompt_cache :: {reason}")),
            }
        }
        Err(reason) => Some(format!("prompt_cache :: {reason}")),
    }
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: PromptCacheMutation,
    totals: &PromptCacheStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=prompt_cache mutation={} passed={} failed={} twice={} stats={:?}",
        seeds.start,
        seeds.end,
        mutation.name(),
        passed,
        failed,
        twice,
        totals,
    );
    if mutation != PromptCacheMutation::None {
        use std::io::{self, Write};

        let name = mutation.name();
        if failed > 0 {
            let _ = writeln!(io::stdout(), "MUTATION {name} caught by {failed} seeds");
            return ExitCode::SUCCESS;
        }
        let _ = writeln!(io::stdout(), "MUTATION {name} NOT caught");
        return ExitCode::FAILURE;
    }
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
