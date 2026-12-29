use std::sync::atomic::{AtomicBool, Ordering};

use nanocode::NanocodeError;

static NAME_WITH_THE_TURN: AtomicBool = AtomicBool::new(false);

#[allow(dead_code)]
pub fn set_name_with_the_turn(early: bool) {
    NAME_WITH_THE_TURN.store(early, Ordering::SeqCst);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TitleTiming {
    WithTheTurn,
    BetweenTurns,
}

#[derive(Debug)]
pub enum Naming {
    Chosen {
        title: String,
    },
    Reading {
        session: String,
        prompt: Option<String>,
    },
    Untitled {
        session: String,
    },
    Waiting {
        session: String,
        prompt: String,
    },
    Generating {
        session: String,
    },
    Titled {
        session: String,
        title: String,
    },
    Unsupported {
        session: String,
    },
}

pub enum TitleUpdate {
    Read(Result<Option<String>, NanocodeError>),
    Generated(Result<Option<String>, NanocodeError>),
    Renamed(Result<Option<String>, String>),
}

pub enum Opened {
    Kept,
    Read,
    Choose(String),
}

pub struct Updated {
    pub naming: Naming,
    pub held_prompt: Option<String>,
    pub notice: Option<String>,
}

impl Naming {
    pub fn session(&self) -> Option<&str> {
        match self {
            Self::Chosen { .. } => None,
            Self::Reading { session, .. }
            | Self::Untitled { session }
            | Self::Waiting { session, .. }
            | Self::Generating { session }
            | Self::Titled { session, .. }
            | Self::Unsupported { session } => Some(session),
        }
    }

    pub fn open(
        naming: &mut Option<Self>,
        session: &str,
        first_prompt: Option<&str>,
        timing: TitleTiming,
    ) -> Opened {
        match naming.take() {
            Some(Self::Chosen { title }) => {
                *naming = Some(Self::Titled {
                    session: session.to_owned(),
                    title: title.clone(),
                });
                Opened::Choose(title)
            }
            Some(current) if current.session() == Some(session) => {
                *naming = Some(current);
                Opened::Kept
            }
            _ => {
                *naming = Some(Self::Reading {
                    session: session.to_owned(),
                    prompt: first_prompt
                        .filter(|_| timing == TitleTiming::BetweenTurns)
                        .map(str::to_owned),
                });
                Opened::Read
            }
        }
    }

    pub fn prompted(&mut self, session: &str, prompt: &str, timing: TitleTiming) -> Option<String> {
        if self.session() != Some(session) {
            return None;
        }
        match self {
            Self::Reading { prompt: held, .. } => {
                held.get_or_insert_with(|| prompt.to_owned());
                None
            }
            Self::Untitled { session } => {
                let session = std::mem::take(session);
                let early = NAME_WITH_THE_TURN.load(Ordering::Relaxed);
                if timing == TitleTiming::BetweenTurns && !early {
                    *self = Self::Waiting {
                        session,
                        prompt: prompt.to_owned(),
                    };
                    return None;
                }
                *self = Self::Generating { session };
                Some(prompt.to_owned())
            }
            _ => None,
        }
    }

    pub fn settled(&mut self, session: &str) -> Option<String> {
        match self {
            Self::Waiting {
                session: waiting,
                prompt,
            } if waiting == session => {
                let prompt = std::mem::take(prompt);
                *self = Self::Generating {
                    session: std::mem::take(waiting),
                };
                Some(prompt)
            }
            _ => None,
        }
    }

    pub fn updated(self, update: TitleUpdate) -> Updated {
        let Some(session) = self.session().map(str::to_owned) else {
            return Updated {
                naming: self,
                held_prompt: None,
                notice: None,
            };
        };
        let mut notice = None;
        let mut held_prompt = match &self {
            Self::Reading { prompt, .. } => prompt.clone(),
            _ => None,
        };
        let naming = match update {
            TitleUpdate::Read(Ok(Some(title)))
            | TitleUpdate::Generated(Ok(Some(title)))
            | TitleUpdate::Renamed(Ok(Some(title))) => Self::Titled { session, title },
            TitleUpdate::Read(Ok(None)) if matches!(self, Self::Waiting { .. }) => self,
            TitleUpdate::Read(Ok(None)) | TitleUpdate::Generated(Ok(None)) => {
                Self::Untitled { session }
            }
            TitleUpdate::Renamed(Ok(None)) => {
                notice = Some("the session was not renamed".to_owned());
                held_prompt = None;
                self
            }
            TitleUpdate::Read(Err(NanocodeError::UnsupportedCapability { .. }))
            | TitleUpdate::Generated(Err(NanocodeError::UnsupportedCapability { .. })) => {
                Self::Unsupported { session }
            }
            TitleUpdate::Read(Err(error)) => {
                notice = Some(format!("session title: {error}"));
                Self::Unsupported { session }
            }
            TitleUpdate::Renamed(Err(error)) => {
                notice = Some(format!("session title: {error}"));
                held_prompt = None;
                self
            }
            TitleUpdate::Generated(Err(error)) => {
                nanocode_trace::warn!(target: "nanocode", %error, "session title generation failed");
                Self::Untitled { session }
            }
        };
        Updated {
            naming,
            held_prompt,
            notice,
        }
    }
}
