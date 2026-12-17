use serde::Deserialize;
use serde_json::{Value, value::RawValue};

use super::{ClaudeCourse, ClaudeDecision, ClaudeFold};
use crate::StopReason;
use crate::agent::{FallbackLatch, refusal_fallback};
use crate::durability_rt::facts::{
    Decision, Fact, FoldError, InputKind, OwnedFact, Replay, Resolved, RewindError, Rewinding,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trigger {
    Prompt,
    Steer,
    AgentMessage,
    ToolResult,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub turn: String,
    pub trigger: Trigger,
    pub category: Option<String>,
    pub latched: bool,
}

#[derive(Deserialize)]
struct Stopped {
    #[serde(default)]
    model: String,
    #[serde(default)]
    stop_reason: Option<StopReason>,
    #[serde(default)]
    stop_details: Option<Value>,
}

#[derive(Deserialize)]
struct Coursed {
    course: ClaudeCourse,
}

const COMPACTION: [&str; 2] = ["compacting", "compacted"];

fn course(decision: &RawValue) -> Option<ClaudeCourse> {
    serde_json::from_str::<Coursed>(decision.get())
        .ok()
        .map(|coursed| coursed.course)
}

fn index(at: usize) -> Result<u32, RewindError> {
    u32::try_from(at)
        .map_err(|_| RewindError::Refused("a Claude conversation outgrows u32 messages".into()))
}

impl ClaudeFold {
    pub const fn latched(&self) -> bool {
        matches!(
            self.course().fallback_latch,
            FallbackLatch::Latched(_) | FallbackLatch::Serving { .. }
        )
    }

    pub fn rewound(
        rewinding: Rewinding<'_, Self>,
    ) -> Result<Vec<OwnedFact<ClaudeDecision>>, RewindError> {
        if !crate::sim::mutated(crate::sim::Mutation::RewindAllowsCompaction)
            && rewinding.decides(&COMPACTION)
        {
            return Err(RewindError::Refused(
                "a compaction since that turn rewrote the context a rewind would cut".into(),
            ));
        }
        let Rewinding {
            current,
            boundary,
            requested,
            turn,
            ..
        } = rewinding;
        let (from, to) = (boundary.messages_len(), current.messages_len());
        if from > to {
            return Err(RewindError::Refused(
                "the Claude context is shorter than it was before that turn".into(),
            ));
        }
        if from > 0 && current.message_at(from - 1) != boundary.message_at(from - 1) {
            return Err(RewindError::Refused(
                "the Claude context before that turn changed since, so the cut would not land on its boundary".into(),
            ));
        }
        if !current.rests_after_cut(from) {
            return Err(RewindError::Refused(
                "the Claude session holds an open turn, a compaction or queued input".into(),
            ));
        }
        let mut decisions = Vec::new();
        if from < to && !crate::sim::mutated(crate::sim::Mutation::RewindSkipsSplice) {
            decisions.push(ClaudeDecision::Splice {
                from: index(from)?,
                to: index(to)?,
                messages: Vec::new(),
            });
        }
        if current.container().is_some() || current.previous_message_id().is_some() {
            decisions.push(ClaudeDecision::Carried {
                container: None,
                previous_message_id: None,
            });
        }
        if let Some(tasks) = cleared_tasks(boundary, current) {
            decisions.push(ClaudeDecision::Tasks(tasks));
        }
        if !crate::sim::mutated(crate::sim::Mutation::RewindKeepsFallbackCourse) {
            decisions.extend(requested.template_since(current));
            let mut course = requested.course().clone();
            course.context_step = boundary.course().context_step;
            if &course != current.course() {
                decisions.push(ClaudeDecision::Course(course));
            }
        }
        if !crate::sim::mutated(crate::sim::Mutation::RewindKeepsAnswered) {
            decisions.extend(boundary.rewound_since(current));
        }
        decisions
            .into_iter()
            .map(|decision| {
                super::facts::decided(true, turn, decision)
                    .map_err(|error| RewindError::Fold(FoldError::Encode(error.to_string())))
            })
            .collect()
    }
}

fn cleared_tasks(boundary: &ClaudeFold, current: &ClaudeFold) -> Option<Value> {
    if boundary.tasks() == current.tasks() {
        return None;
    }
    match boundary.tasks() {
        Some(tasks) => Some(tasks.clone()),
        None => fresh_tasks(),
    }
}

#[cfg(not(target_family = "wasm"))]
fn fresh_tasks() -> Option<Value> {
    crate::tools::tasks::ClaudeTasks::new().snapshot().ok()
}

#[cfg(target_family = "wasm")]
const fn fresh_tasks() -> Option<Value> {
    None
}

pub fn refusal(replay: &Replay) -> Result<Option<Refusal>, FoldError> {
    let mut prompt: Option<String> = None;
    let mut trigger = Trigger::Prompt;
    let mut latch = FallbackLatch::Main;
    let mut episode: Option<Refusal> = None;
    let mut latest: Option<Refusal> = None;
    let mut coursed = |course: ClaudeCourse, episode: &mut Option<Refusal>| {
        if course.fallback_latch.is_main() {
            *episode = None;
        }
        latch = course.fallback_latch;
    };
    replay.visit(|_, fact: Resolved<'_>| match fact {
        Fact::Input(input) => match &input.kind {
            InputKind::Prompt => {
                prompt = Some(input.turn.clone());
                trigger = Trigger::Prompt;
            }
            InputKind::Steer { .. } => trigger = Trigger::Steer,
            InputKind::AgentMessage(_) => trigger = Trigger::AgentMessage,
            InputKind::Harness => {
                if let Some(course) = course(input.value) {
                    coursed(course, &mut episode);
                }
            }
            InputKind::Edit { .. } => {}
        },
        Fact::EffectResult(_) => trigger = Trigger::ToolResult,
        Fact::Decision(Decision::Backend(decision)) => {
            if let Some(course) = course(decision) {
                coursed(course, &mut episode);
            }
        }
        Fact::ModelOut(out) => {
            let Ok(stopped) = serde_json::from_str::<Stopped>(out.response.get()) else {
                return;
            };
            if stopped.stop_reason != Some(StopReason::Refusal) {
                return;
            }
            let Some(turn) = prompt.clone() else {
                return;
            };
            let refused = Refusal {
                turn,
                trigger,
                category: stopped
                    .stop_details
                    .as_ref()
                    .and_then(|details| details.get("category"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                latched: false,
            };
            if episode.is_none()
                && refusal_fallback(&stopped.model, stopped.stop_details.as_ref()).is_some()
            {
                episode = Some(refused.clone());
            }
            latest = Some(refused);
        }
        _ => {}
    })?;
    let latched = matches!(
        latch,
        FallbackLatch::Latched(_) | FallbackLatch::Serving { .. }
    );
    let chosen = match latch.is_main() {
        true => latest,
        false => episode.or(latest),
    };
    Ok(chosen.map(|refused| Refusal { latched, ..refused }))
}
