use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use nanocode_agent_core::{
    Agent, NanocodeError,
    compaction::{InstructionsFor, InstructionsSource},
};
use nanocode_sync::{Atom, Signal};

#[derive(Clone)]
pub struct Render {
    text: Arc<str>,
    asked: Arc<Signal>,
    answer: Arc<Signal>,
}

impl Render {
    pub fn held(text: &str) -> Self {
        Self {
            text: Arc::from(text),
            asked: Arc::new(Signal::new()),
            answer: Arc::new(Signal::new()),
        }
    }

    pub fn now(text: &str) -> Self {
        let render = Self::held(text);
        render.answer();
        render
    }

    pub async fn asked(&self) {
        self.asked.wait().await;
    }

    pub fn is_asked(&self) -> bool {
        self.asked.is_fired()
    }

    pub fn answer(&self) {
        self.answer.fire();
    }

    async fn answered(&self) -> String {
        self.asked.fire();
        self.answer.wait().await;
        self.text.to_string()
    }
}

struct State {
    text: Atom<String>,
    turn: Atom<Option<Render>>,
    install: Atom<Option<Render>>,
    fails: AtomicBool,
    turns: AtomicU64,
    installs: AtomicU64,
}

impl State {
    async fn answered(&self, slot: &Atom<Option<Render>>) -> String {
        let held = Option::clone(&slot.get());
        if let Some(render) = held {
            let text = render.answered().await;
            slot.set(None);
            self.text.set(text);
        }
        String::clone(&self.text.get())
    }
}

#[derive(Clone)]
pub struct Host(Arc<State>);

impl Host {
    pub fn new(text: &str) -> Self {
        Self(Arc::new(State {
            text: Atom::new(text.to_owned()),
            turn: Atom::new(None),
            install: Atom::new(None),
            fails: AtomicBool::new(false),
            turns: AtomicU64::new(0),
            installs: AtomicU64::new(0),
        }))
    }

    pub fn of(agent: &Agent, text: &str) -> Result<Self, String> {
        let host = Self::new(text);
        agent
            .set_instructions_source(host.source())
            .map_err(|error| format!("set the instructions source: {error}"))?;
        Ok(host)
    }

    pub fn source(&self) -> InstructionsSource {
        let state = Arc::clone(&self.0);
        Arc::new(move |reason| {
            let state = Arc::clone(&state);
            Box::pin(async move {
                let (asks, slot) = match reason {
                    InstructionsFor::Turn => (&state.turns, &state.turn),
                    InstructionsFor::Install(_) => (&state.installs, &state.install),
                };
                asks.fetch_add(1, Ordering::SeqCst);
                if state.fails.load(Ordering::SeqCst) {
                    return Err(NanocodeError::InvalidRequest(
                        "the host cannot render its instructions".into(),
                    ));
                }
                Ok(state.answered(slot).await)
            })
        })
    }

    pub fn edit(&self, text: &str) {
        self.0.text.set(text.to_owned());
    }

    pub fn answer_turn(&self, render: &Render) {
        self.0.turn.set(Some(render.clone()));
    }

    pub fn answer_install(&self, render: &Render) {
        self.0.install.set(Some(render.clone()));
    }

    pub fn fail(&self, fails: bool) {
        self.0.fails.store(fails, Ordering::SeqCst);
    }

    pub fn turns(&self) -> u64 {
        self.0.turns.load(Ordering::SeqCst)
    }

    pub fn installs(&self) -> u64 {
        self.0.installs.load(Ordering::SeqCst)
    }
}
