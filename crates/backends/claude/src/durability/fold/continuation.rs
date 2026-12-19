use nanocode_durability_core::{Decision, Fact, InputKind, Marker, Outcome, TurnStatus};
use nanocode_gatelog::Hash;
use nanocode_gates::{Continuation, GatesError, HistoryFact};
use serde_json::value::{RawValue, to_raw_value};

use super::{ClaudeDecision, ClaudeFold, Phase, StopReason, message_digest};

type Result<T> = std::result::Result<T, GatesError>;

fn invalid(reason: impl ToString) -> GatesError {
    GatesError::Facts(reason.to_string())
}

impl Continuation for ClaudeFold {
    fn history(&self) -> Result<Vec<Hash>> {
        if !matches!(self.phase, Phase::Ready)
            || self.indexed
            || self.open.is_some()
            || !self.pending.is_empty()
            || !self.unplaced.is_empty()
            || !self.inputs.is_empty()
            || !self.nested.is_empty()
            || !self.abandoned.is_empty()
            || !self.settled.is_empty()
            || self
                .answered
                .as_ref()
                .is_some_and(|last| last.stop == Some(StopReason::PauseTurn))
        {
            return Err(invalid("Claude history has pending or unsupported state"));
        }
        self.messages
            .iter()
            .map(|kept| {
                let message = kept
                    .message()
                    .ok_or_else(|| invalid("missing Claude message"))?;
                Ok(*message_digest(&message).as_bytes())
            })
            .collect()
    }

    fn committed_template(&self) -> Result<Option<HistoryFact>> {
        self.rendering_head(&[])
    }

    fn prepare(&self, target: &Self, suffix: &mut Vec<HistoryFact>) -> Result<()> {
        let cut = u32::try_from(self.messages.len()).map_err(invalid)?;
        let base = u32::try_from(target.messages.len()).map_err(invalid)?;
        for fact in suffix.iter_mut() {
            let raw = match fact {
                Fact::Input(input) if input.kind == InputKind::Harness => &mut input.value,
                Fact::Decision(Decision::Backend(raw)) => raw,
                _ => continue,
            };
            let mut decision =
                serde_json::from_str::<ClaudeDecision>(raw.get()).map_err(invalid)?;
            match &mut decision {
                ClaudeDecision::Splice { from, to, .. } => {
                    for at in [from, to] {
                        *at = at
                            .checked_sub(cut)
                            .and_then(|n| base.checked_add(n))
                            .ok_or_else(|| invalid("a Claude splice crosses the fork cut"))?;
                    }
                    *raw = to_raw_value(&decision).map_err(invalid)?;
                }
                ClaudeDecision::Compacting { .. }
                | ClaudeDecision::Compacted { .. }
                | ClaudeDecision::Indexed => return Err(invalid("source replaced Claude history")),
                ClaudeDecision::Rewound { .. } => {
                    return Err(invalid("source rewound Claude history after the fork cut"));
                }
                _ => {}
            }
        }
        self.restore_standing(target, suffix)
    }
}

impl ClaudeFold {
    fn standing_seed(&self, target: &Self) -> Result<Vec<ClaudeDecision>> {
        let mut seed = Vec::new();
        if self.course != target.course {
            seed.push(ClaudeDecision::Course(self.course.clone()));
        }
        if self.tasks != target.tasks {
            let tasks = self
                .tasks
                .clone()
                .ok_or_else(|| invalid("unexpected fork tasks"))?;
            seed.push(ClaudeDecision::Tasks(tasks));
        }
        if self.code_calls.total == target.code_calls.total
            && (self.code_calls.rounds != target.code_calls.rounds
                || self.code_calls.omitted != target.code_calls.omitted)
        {
            return Err(invalid("the fork replaced the code round history"));
        }
        if self.code_calls.total != target.code_calls.total {
            if !target.code_calls.is_empty() {
                return Err(invalid("the fork changed the code round history"));
            }
            seed.push(ClaudeDecision::CodeCalls {
                total: self.code_calls.total,
                omitted: self.code_calls.omitted,
                rounds: self.code_calls.rounds.iter().cloned().collect(),
            });
        }
        Ok(seed)
    }

    fn rendering_head(&self, suffix: &[HistoryFact]) -> Result<Option<HistoryFact>> {
        let Some(template) = self.template.as_ref() else {
            if crate::sim::mutated(crate::sim::Mutation::ContinuationHeadRequired) {
                return Err(invalid("missing source rendering"));
            }
            return renders_first(suffix)?
                .then_some(None)
                .ok_or_else(|| invalid("missing source rendering"));
        };
        let rendering = template
            .rendering
            .as_ref()
            .ok_or_else(|| invalid("missing render policy"))?;
        let head = ClaudeDecision::Rendering {
            host_binding: template.host_binding.clone(),
            request: template.request.clone(),
            tool_result_tokens: template.tool_result_tokens,
            tool_output_max_chars: template.tool_output_max_chars,
            policy: rendering.policy.clone(),
            wire_profile: rendering.wire_profile.clone(),
            settings: template.settings.clone(),
        };
        Ok(Some(Fact::Decision(Decision::Backend(
            to_raw_value(&head).map_err(invalid)?,
        ))))
    }

    fn restore_standing(&self, target: &Self, suffix: &mut Vec<HistoryFact>) -> Result<()> {
        let seed = self.standing_seed(target)?;
        if !suffix.is_empty()
            && let Some(head) = self.rendering_head(suffix)?
        {
            suffix.insert(0, head);
        }
        if seed.is_empty() {
            return Ok(());
        }
        let turn = nanocode_platform::uuid_v7().to_string();
        let mut prefix = Vec::new();
        for decision in seed {
            let input = super::super::facts::decided(true, &turn, decision).map_err(invalid)?;
            let Fact::Input(input) = input else {
                return Err(invalid("expected a Claude harness decision"));
            };
            prefix.push(Fact::Input(input));
        }
        prefix.push(Fact::Marker(Marker::Status {
            turn,
            status: TurnStatus::Finished {
                last: 0,
                outcome: Outcome::Completed,
                result: RawValue::NULL.to_owned(),
                cost_usd: None,
            },
        }));
        suffix.splice(..0, prefix);
        Ok(())
    }
}

fn renders_first(suffix: &[HistoryFact]) -> Result<bool> {
    if crate::sim::mutated(crate::sim::Mutation::ContinuationRenderUnchecked) {
        return Ok(true);
    }
    for fact in suffix {
        let raw = match fact {
            Fact::ModelOut(_) => return Ok(false),
            Fact::Input(input) if input.kind == InputKind::Harness => &input.value,
            Fact::Decision(Decision::Backend(raw)) => raw,
            _ => continue,
        };
        if let ClaudeDecision::Template { .. } | ClaudeDecision::Rendering { .. } =
            serde_json::from_str::<ClaudeDecision>(raw.get()).map_err(invalid)?
        {
            return Ok(true);
        }
    }
    Ok(true)
}
