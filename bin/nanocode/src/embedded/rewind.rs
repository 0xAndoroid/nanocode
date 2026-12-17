use std::sync::Arc;

use nanocode::{
    HarnessFamily,
    claude::durability::refusal,
    durability::facts::{FactLog, Folded},
    gates::{AntigravityFold, ClaudeFold, CodexFold, GateFactLog, PiFold},
};

pub use nanocode::claude::durability::{Refusal, Trigger};
pub use nanocode::durability::facts::{PromptTurn, RewindError};

use super::{Error, OpenOptions};
use crate::host;

pub enum Rewind {
    Before(String),
    Refusal,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rewound {
    pub dropped: Vec<String>,
    pub refusal: Option<Refusal>,
    pub was_latched: bool,
    pub latched: bool,
}

async fn logged(
    options: &OpenOptions,
) -> Result<(Arc<GateFactLog>, nanocode::ModelSelection), Error> {
    let id = options
        .resume_session_id
        .as_deref()
        .ok_or(Error::SessionNotFound)?;
    let model = options.selection()?;
    let (_, gates) = host::open_gate_store(&options.home, &model, true).await?;
    if !gates.holds(id).await.map_err(host::Error::from)? {
        return Err(Error::SessionNotFound);
    }
    Ok((gates.facts().log(id), model))
}

pub async fn turns(options: &OpenOptions) -> Result<Vec<PromptTurn>, Error> {
    let (log, _) = logged(options).await?;
    let replay = FactLog::replay(&*log).await.map_err(RewindError::from)?;
    Ok(replay.prompt_turns())
}

pub async fn rewind(options: &OpenOptions, rewind: Rewind) -> Result<Rewound, Error> {
    let (log, model) = logged(options).await?;
    let family = model.family();
    let replay = FactLog::replay(&*log).await.map_err(RewindError::from)?;
    let turns = replay.prompt_turns();
    if let Some(open) = turns.last().filter(|turn| !turn.finished) {
        return Err(RewindError::Unfinished(open.request_id.clone()).into());
    }
    let (before, refused) = match rewind {
        Rewind::Before(turn) => (turn, None),
        Rewind::Refusal if family != HarnessFamily::Claude => {
            return Err(RewindError::Refused(format!(
                "a refusal fallback runs only in Claude sessions, and this one runs on {family}"
            ))
            .into());
        }
        Rewind::Refusal => match refusal(&replay).map_err(RewindError::from)? {
            Some(refused) => (refused.turn.clone(), Some(refused)),
            None => return Ok(Rewound::default()),
        },
    };
    if !turns.iter().any(|turn| turn.request_id == before) {
        return Err(RewindError::UnknownTurn(before).into());
    }
    log.claim().await.map_err(host::Error::from)?;
    let (dropped, was_latched, latched) = dropped(&*log, &family, &before).await?;
    log.ack().await.map_err(host::Error::from)?;
    Ok(Rewound {
        dropped,
        refusal: refused,
        was_latched,
        latched,
    })
}

async fn dropped(
    log: &dyn FactLog,
    family: &HarnessFamily,
    before: &str,
) -> Result<(Vec<String>, bool, bool), RewindError> {
    if *family == HarnessFamily::Claude {
        let mut was_latched = false;
        let (folded, dropped) = Folded::<ClaudeFold>::rewind(log, before, |rewinding| {
            was_latched = rewinding.current.latched();
            ClaudeFold::rewound(rewinding)
        })
        .await?;
        Ok((dropped, was_latched, folded.state().latched()))
    } else if *family == HarnessFamily::Codex {
        Folded::<CodexFold>::rewind(log, before, CodexFold::rewound)
            .await
            .map(|(_, dropped)| (dropped, false, false))
    } else if family.as_str() == nanocode::antigravity::FAMILY {
        Folded::<AntigravityFold>::rewind(log, before, AntigravityFold::rewound)
            .await
            .map(|(_, dropped)| (dropped, false, false))
    } else if family.as_str() == nanocode::pi::FAMILY {
        Folded::<PiFold>::rewind(log, before, PiFold::rewound)
            .await
            .map(|(_, dropped)| (dropped, false, false))
    } else {
        Err(RewindError::Refused(format!(
            "sessions on {family} keep no gate log to rewind"
        )))
    }
}
