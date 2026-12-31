use serde::Deserialize;
use serde_json::{Value, value::RawValue};

use super::{ClaudeCourse, ClaudeDecision, ClaudeFold};
use crate::StopReason;
use crate::agent::{FallbackLatch, refusal_fallback};
use crate::durability_rt::facts::{
    Decision, Fact, FoldError, InputKind, OwnedFact, Replay, Resolved, RewindError, Rewinding,
};
pub use nanocode_durability_core::RefusalTrigger as Trigger;
use nanocode_durability_core::TailTurn;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub turn: String,
    pub trigger: Trigger,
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
struct Decided {
    #[serde(default)]
    course: Option<ClaudeCourse>,
    #[serde(default)]
    compacted: Option<Installed>,
}

#[derive(Deserialize)]
struct Installed {
    #[serde(default)]
    lasting: Course,
    #[serde(default)]
    tail_turns: Vec<TailTurn>,
}

#[derive(Default, Deserialize)]
struct Course {
    #[serde(default)]
    course: ClaudeCourse,
}

const COMPACTION: [&str; 2] = ["compacting", "compacted"];

fn index(at: usize) -> Result<u32, RewindError> {
    u32::try_from(at)
        .map_err(|_| RewindError::Refused("a Claude conversation outgrows u32 messages".into()))
}

fn decided(decision: &RawValue) -> Option<Decided> {
    serde_json::from_str(decision.get()).ok()
}

impl ClaudeFold {
    pub const fn latched(&self) -> bool {
        on_fallback(&self.course().fallback_latch)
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
            tail,
            refusal,
            requested,
            turn,
            ..
        } = rewinding;
        let from = tail.unwrap_or_else(|| boundary.messages_len());
        let to = current.messages_len();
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
            decisions.extend(requested.template_since(current, refusal.is_some()));
            let mut course = requested.course().clone();
            course.context_step = boundary.course().context_step;
            if refusal.is_some() {
                course.fallback_latch = FallbackLatch::Main;
            }
            course.main_cached_prefix = None;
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

const fn on_fallback(latch: &FallbackLatch) -> bool {
    matches!(
        latch,
        FallbackLatch::Latched(_) | FallbackLatch::Serving { .. }
    )
}

fn coursed(course: ClaudeCourse, latch: &mut FallbackLatch, fell_back: &mut bool) {
    *fell_back |= on_fallback(&course.fallback_latch);
    *latch = course.fallback_latch;
}

fn ended_turn(episode: &mut Option<Refusal>, fell_back: &mut bool, latch: &FallbackLatch) {
    if !*fell_back {
        *episode = None;
    }
    *fell_back = on_fallback(latch);
}

pub fn refusal(replay: &Replay) -> Result<Option<Refusal>, FoldError> {
    let live = replay.prompt_turns();
    let rewound = |turn: &str| {
        !live.iter().any(|held| held.request_id == turn)
            && !crate::sim::mutated(crate::sim::Mutation::RewoundTailRefusalRead)
    };
    let mut prompt: Option<String> = None;
    let mut trigger = Trigger::Prompt;
    let mut latch = FallbackLatch::Main;
    let mut fell_back = false;
    let mut episode: Option<Refusal> = None;
    let mut latest: Option<Refusal> = None;
    replay.visit(|_, fact: Resolved<'_>| match fact {
        Fact::Input(input) => match &input.kind {
            InputKind::Prompt => {
                ended_turn(&mut episode, &mut fell_back, &latch);
                prompt = Some(input.turn.clone());
                trigger = Trigger::Prompt;
            }
            InputKind::Steer { .. } => trigger = Trigger::Steer,
            InputKind::AgentMessage(_) => trigger = Trigger::AgentMessage,
            InputKind::Harness => {
                if let Some(course) = decided(input.value).and_then(|decided| decided.course) {
                    coursed(course, &mut latch, &mut fell_back);
                }
            }
            InputKind::Edit { .. } => {}
        },
        Fact::EffectResult(_) => trigger = Trigger::ToolResult,
        Fact::Decision(Decision::Backend(decision)) => {
            let Some(Decided { course, compacted }) = decided(decision) else {
                return;
            };
            if let Some(course) = course {
                coursed(course, &mut latch, &mut fell_back);
            }
            let Some(installed) = compacted else {
                return;
            };
            (episode, latest, fell_back) = (None, None, false);
            for tail in installed.tail_turns {
                ended_turn(&mut episode, &mut fell_back, &FallbackLatch::Main);
                if let Some(refused) = tail.refusal
                    && !rewound(&tail.request_id)
                    && !crate::sim::mutated(crate::sim::Mutation::TailRefusalUnread)
                {
                    let refusal = Refusal {
                        turn: tail.request_id.clone(),
                        trigger: refused.trigger,
                        latched: false,
                    };
                    if refused.fallback {
                        fell_back = true;
                        episode.get_or_insert_with(|| refusal.clone());
                    }
                    latest = Some(refusal);
                }
                prompt = Some(tail.request_id);
            }
            coursed(installed.lasting.course, &mut latch, &mut fell_back);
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
                latched: false,
            };
            if refusal_fallback(&stopped.model, stopped.stop_details.as_ref()).is_some() {
                fell_back = true;
                episode.get_or_insert_with(|| refused.clone());
            }
            latest = Some(refused);
        }
        _ => {}
    })?;
    ended_turn(&mut episode, &mut fell_back, &latch);
    let latched = on_fallback(&latch);
    let chosen = episode.or(latest);
    Ok(chosen.map(|refused| Refusal { latched, ..refused }))
}
