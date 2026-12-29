mod wire;

use std::{ops::Range, process::ExitCode};

use nanocode::NanocodeError;

use crate::{
    naming_state::{self, Naming, Opened, TitleTiming, TitleUpdate},
    rng::{FNV_OFFSET, Rng, fnv},
};

const STEPS_MIN: u64 = 20;
const STEPS_MAX: u64 = 120;
const SESSIONS_MAX: usize = 3;
const QUEUE_MAX: usize = 3;
const HOSTED_PPM: u64 = 250_000;
const UNTITLED_PPM: u64 = 100_000;
const FAILED_PPM: u64 = 100_000;
const SETTLED_BEFORE_RESUME_PPM: u64 = 500_000;
const DRAIN_ROUNDS_MAX: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamingMutation {
    None,
    NameWithTheTurn,
    ForgetFirstPrompt,
    MissSettledTurn,
    IgnoreTitleThinking,
}

impl NamingMutation {
    const ALL: [Self; 5] = [
        Self::None,
        Self::NameWithTheTurn,
        Self::ForgetFirstPrompt,
        Self::MissSettledTurn,
        Self::IgnoreTitleThinking,
    ];

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mutation| mutation.name() == name)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::NameWithTheTurn => "name_with_the_turn",
            Self::ForgetFirstPrompt => "forget_first_prompt",
            Self::MissSettledTurn => "miss_settled_turn",
            Self::IgnoreTitleThinking => "ignore_title_thinking",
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
pub struct NamingStats {
    pub seeds: u64,
    pub turns: u64,
    pub generated: u64,
    pub waited: u64,
    pub renamed: u64,
    pub switched: u64,
    pub killed: u64,
}

impl NamingStats {
    pub const fn add(&mut self, other: &Self) {
        self.seeds += other.seeds;
        self.turns += other.turns;
        self.generated += other.generated;
        self.waited += other.waited;
        self.renamed += other.renamed;
        self.switched += other.switched;
        self.killed += other.killed;
    }
}

#[derive(Default)]
struct Session {
    title: Option<String>,
    prompts: Vec<String>,
    settled: usize,
    unnamed_answers: usize,
}

enum Request {
    Read { session: usize },
    Generate { session: usize, prompt: String },
}

impl Request {
    const fn session(&self) -> usize {
        match self {
            Self::Read { session } | Self::Generate { session, .. } => *session,
        }
    }
}

enum Answer {
    Titled,
    Untitled,
    Failed,
}

struct Terminal {
    timing: TitleTiming,
    mutation: NamingMutation,
    sessions: Vec<Session>,
    current: usize,
    running: bool,
    queue: Vec<String>,
    naming: Option<Naming>,
    requests: Vec<Request>,
    trace: u64,
    stats: NamingStats,
    typed: usize,
}

fn id(session: usize) -> String {
    format!("session-{session}")
}

impl Terminal {
    fn note(&mut self, what: &str) {
        self.trace = fnv(self.trace, what.as_bytes());
        self.trace = fnv(self.trace, format!("{:?}", self.naming).as_bytes());
    }

    fn open(&mut self, session: usize) {
        self.current = session;
        self.queue.clear();
        let first = self.sessions[session].prompts.first().cloned();
        let first = first.filter(|_| self.mutation != NamingMutation::ForgetFirstPrompt);
        let name = id(session);
        match Naming::open(&mut self.naming, &name, first.as_deref(), self.timing) {
            Opened::Read => self.requests.push(Request::Read { session }),
            Opened::Kept => {}
            Opened::Choose(title) => self.sessions[session].title = Some(title),
        }
        self.note("open");
    }

    fn check_request(&self, prompt: &String) -> Result<(), String> {
        let state = &self.sessions[self.current];
        if self.timing == TitleTiming::BetweenTurns {
            if self.running {
                return Err("a title was requested while a turn ran".to_owned());
            }
            if state.settled == 0 {
                return Err("a title was requested before the first turn settled".to_owned());
            }
            if state.unnamed_answers == 0 && state.prompts.first() != Some(prompt) {
                return Err(format!(
                    "the title came from {prompt:?}, not the first prompt"
                ));
            }
        }
        Ok(())
    }

    fn generate(&mut self, prompt: String) -> Result<(), String> {
        self.check_request(&prompt)?;
        self.requests.push(Request::Generate {
            session: self.current,
            prompt,
        });
        self.stats.generated += 1;
        self.note("generate");
        Ok(())
    }

    fn launch(&mut self, prompt: String, resumed: bool) -> Result<(), String> {
        let hosted_untitled = self.timing == TitleTiming::WithTheTurn
            && matches!(self.naming, Some(Naming::Untitled { .. }));
        let name = id(self.current);
        let requested = self
            .naming
            .as_mut()
            .and_then(|naming| naming.prompted(&name, &prompt, self.timing));
        if hosted_untitled && requested.is_none() {
            return Err("a hosted session was not named with its turn".to_owned());
        }
        if !resumed {
            self.sessions[self.current].prompts.push(prompt);
        }
        self.running = true;
        self.stats.turns += 1;
        self.note("launch");
        requested.map_or(Ok(()), |prompt| self.generate(prompt))
    }

    fn settle(&mut self) -> Result<(), String> {
        self.running = false;
        self.sessions[self.current].settled += 1;
        self.note("settle");
        if self.queue.is_empty() {
            return Ok(());
        }
        let next = self.queue.remove(0);
        self.launch(next, false)
    }

    fn idle(&mut self) -> Result<(), String> {
        let waiting = matches!(self.naming, Some(Naming::Waiting { .. }));
        if !waiting || self.running || self.mutation == NamingMutation::MissSettledTurn {
            return Ok(());
        }
        self.stats.waited += 1;
        let name = id(self.current);
        let prompt = self
            .naming
            .as_mut()
            .and_then(|naming| naming.settled(&name))
            .ok_or("a waiting session gave up no prompt between turns")?;
        self.generate(prompt)
    }

    fn update(&mut self, session: usize, update: TitleUpdate) -> Result<(), String> {
        let name = id(session);
        if self.naming.as_ref().and_then(Naming::session) != Some(name.as_str()) {
            return Ok(());
        }
        let previous = self.naming.take().ok_or("a named session has a naming")?;
        let updated = previous.updated(update);
        self.naming = Some(updated.naming);
        self.note("update");
        let Some(prompt) = updated.held_prompt else {
            return Ok(());
        };
        let requested = self
            .naming
            .as_mut()
            .and_then(|naming| naming.prompted(&name, &prompt, self.timing));
        requested.map_or(Ok(()), |prompt| self.generate(prompt))
    }

    fn answer(&mut self, request: Request, answer: Answer) -> Result<(), String> {
        let session = request.session();
        let state = &mut self.sessions[session];
        let update = match (request, answer) {
            (Request::Read { .. }, _) => TitleUpdate::Read(Ok(state.title.clone())),
            (Request::Generate { prompt, .. }, Answer::Titled) => {
                state.title.get_or_insert_with(|| format!("about {prompt}"));
                TitleUpdate::Generated(Ok(state.title.clone()))
            }
            (Request::Generate { .. }, Answer::Untitled) => {
                state.unnamed_answers += 1;
                TitleUpdate::Generated(Ok(None))
            }
            (Request::Generate { .. }, Answer::Failed) => {
                state.unnamed_answers += 1;
                TitleUpdate::Generated(Err(NanocodeError::AgentStopped))
            }
        };
        self.update(session, update)
    }

    fn kill_and_resume(&mut self, rng: &mut Rng) -> Result<(), String> {
        self.stats.killed += 1;
        self.naming = None;
        self.requests.clear();
        let interrupted = std::mem::take(&mut self.running);
        self.open(self.current);
        if !interrupted {
            return Ok(());
        }
        if rng.chance(SETTLED_BEFORE_RESUME_PPM) {
            self.sessions[self.current].settled += 1;
            return Ok(());
        }
        let prompt = self.sessions[self.current]
            .prompts
            .last()
            .cloned()
            .ok_or("an interrupted turn has a prompt")?;
        self.launch(prompt, true)
    }

    fn type_prompt(&mut self) -> Result<(), String> {
        self.typed += 1;
        let prompt = format!("prompt {}", self.typed);
        if !self.running {
            return self.launch(prompt, false);
        }
        if self.queue.len() < QUEUE_MAX {
            self.queue.push(prompt);
        }
        Ok(())
    }

    fn answer_one(&mut self, rng: &mut Rng) -> Result<(), String> {
        let request = self.requests.remove(rng.pick(self.requests.len()));
        let answer = if rng.chance(UNTITLED_PPM) {
            Answer::Untitled
        } else if rng.chance(FAILED_PPM) {
            Answer::Failed
        } else {
            Answer::Titled
        };
        self.answer(request, answer)
    }

    fn switch(&mut self, rng: &mut Rng) {
        self.stats.switched += 1;
        if self.sessions.len() < SESSIONS_MAX {
            self.sessions.push(Session::default());
            self.open(self.sessions.len() - 1);
        } else {
            self.open(rng.pick(self.sessions.len()));
        }
    }

    fn rename(&mut self) -> Result<(), String> {
        self.stats.renamed += 1;
        let title = format!("chosen {}", self.stats.renamed);
        self.sessions[self.current].title = Some(title.clone());
        self.update(self.current, TitleUpdate::Renamed(Ok(Some(title))))
    }

    fn step(&mut self, rng: &mut Rng) -> Result<(), String> {
        match rng.below(20) {
            0..=5 => self.type_prompt()?,
            6..=9 if self.running => self.settle()?,
            10..=15 if !self.requests.is_empty() => self.answer_one(rng)?,
            16 | 17 if !self.running => self.switch(rng),
            18 => self.kill_and_resume(rng)?,
            19 if !self.sessions[self.current].prompts.is_empty() => self.rename()?,
            _ => {}
        }
        self.idle()
    }

    fn drain(&mut self) -> Result<(), String> {
        for _ in 0..DRAIN_ROUNDS_MAX {
            if self.running {
                self.settle()?;
            } else if let Some(request) = self.requests.pop() {
                self.answer(request, Answer::Titled)?;
            } else {
                return Ok(());
            }
            self.idle()?;
        }
        Err("the terminal never came to rest".to_owned())
    }

    fn check_titles(&mut self) -> Result<(), String> {
        for session in 0..self.sessions.len() {
            if self.current != session {
                self.open(session);
                self.drain()?;
            }
            let state = &self.sessions[session];
            let owed = self.timing == TitleTiming::BetweenTurns
                && !state.prompts.is_empty()
                && state.unnamed_answers == 0;
            if owed && state.title.is_none() {
                return Err(format!("{} lost its title", id(session)));
            }
            if let Some(Naming::Titled { title, .. }) = &self.naming
                && state.title.as_ref() != Some(title)
            {
                return Err(format!("{} shows {title:?}, not its title", id(session)));
            }
        }
        Ok(())
    }
}

struct Outcome {
    digest: u64,
    wrong: Option<String>,
    stats: NamingStats,
    shape: String,
}

fn simulate(seed: u64, mutation: NamingMutation) -> Outcome {
    naming_state::set_name_with_the_turn(mutation == NamingMutation::NameWithTheTurn);
    let mut rng = Rng::derive(seed, "naming");
    let timing = if rng.chance(HOSTED_PPM) {
        TitleTiming::WithTheTurn
    } else {
        TitleTiming::BetweenTurns
    };
    let mut terminal = Terminal {
        timing,
        mutation,
        sessions: vec![Session::default()],
        current: 0,
        running: false,
        queue: Vec::new(),
        naming: None,
        requests: Vec::new(),
        trace: FNV_OFFSET,
        stats: NamingStats {
            seeds: 1,
            ..NamingStats::default()
        },
        typed: 0,
    };
    terminal.open(0);
    let steps = rng.range(STEPS_MIN, STEPS_MAX);
    let wrong = (0..steps)
        .try_for_each(|_| terminal.step(&mut rng))
        .and_then(|()| terminal.drain())
        .and_then(|()| terminal.check_titles())
        .and_then(|()| wire::check(seed, mutation))
        .err();
    naming_state::set_name_with_the_turn(false);
    Outcome {
        digest: terminal.trace,
        wrong,
        stats: terminal.stats,
        shape: format!("timing={timing:?} steps={steps}"),
    }
}

pub fn judge(
    seed: u64,
    mutation: NamingMutation,
    twice: bool,
    verbose: bool,
    totals: &mut NamingStats,
) -> Option<String> {
    let first = simulate(seed, mutation);
    totals.add(&first.stats);
    if verbose {
        println!("seed {seed} digest {:016x} {}", first.digest, first.shape);
    }
    if first.wrong.is_some() || !twice {
        return first
            .wrong
            .map(|message| format!("{} :: {message}", first.shape));
    }
    let second = simulate(seed, mutation);
    (second.digest != first.digest || second.wrong.is_some()).then(|| {
        format!(
            "{} :: nondeterminism: trace digest {:016x} then {:016x}",
            first.shape, first.digest, second.digest
        )
    })
}

pub fn replay(seed: u64, mutation: NamingMutation) -> String {
    let mut command = format!("nanocode-sim --scenario naming --seed {seed}");
    if mutation != NamingMutation::None {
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
    mutation: NamingMutation,
    totals: &NamingStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=naming mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        NamingMutation::None if failed == 0 => ExitCode::SUCCESS,
        NamingMutation::None => ExitCode::FAILURE,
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
