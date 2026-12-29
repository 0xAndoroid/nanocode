mod state;

use crate::app::{App, AppEvent};
use crate::host::Route;
use crate::tempo::Tempo;
use nanocode::agent::input::PromptMessageRole;
use nanocode::antigravity::FAMILY;
use nanocode::{
    Agent, ClaudeModel, Model, ModelSelection, ModelTransport, NanocodeError, SessionTitle,
};
use nanocode_sync::{mpsc::UnboundedSender, watch};
use nanocode_tui::transcript::NoticeLevel;

pub(crate) use state::{Naming, TitleUpdate};
use state::{Opened, TitleTiming};

fn title_model(model: &ModelSelection, route: Route) -> ModelSelection {
    let native = matches!(route, Route::Native) && model.family().as_str() != FAMILY;
    match route {
        Route::Boundless => Tempo::boundless_model("anthropic/claude-haiku-5.5"),
        _ if native && model.is_anthropic_model() => {
            ModelSelection::new(model.family(), ClaudeModel::Haiku45.as_str())
        }
        _ if native && model.is_openai_model() => {
            ModelSelection::new(model.family(), Model::Luna.as_str())
        }
        _ => model.clone(),
    }
}

const fn title_timing(route: Route) -> TitleTiming {
    match route {
        Route::Offline => TitleTiming::BetweenTurns,
        Route::Native | Route::Tempo | Route::Boundless | Route::OpenCodeGo | Route::OpenRouter => {
            TitleTiming::WithTheTurn
        }
    }
}

async fn title_of(
    agent: &Agent,
    content: String,
    model: ModelSelection,
    route: Route,
) -> Result<Option<String>, NanocodeError> {
    let lowest = model.capabilities(ModelTransport::Native).thinking().next();
    match lowest.filter(|_| route == Route::Offline && model.as_codex().is_some()) {
        Some(thinking) => {
            agent
                .generate_title_with_thinking(content, model, thinking)
                .await
        }
        None => agent.generate_title_with_model(content, model).await,
    }
}

pub(crate) fn chosen_title(args: &crate::cli::SessionArgs) -> crate::host::Result<Option<String>> {
    match &args.name {
        Some(title) if title.trim().is_empty() || title.chars().any(char::is_control) => {
            Err("--name must be one non-empty line".into())
        }
        name => Ok(name.clone()),
    }
}

pub(crate) fn rex_tab_titles(tx: UnboundedSender<AppEvent>) -> Option<watch::Sender<String>> {
    let block = crate::rex::current_block()?;
    let (titles, mut pending) = watch::channel(String::new());
    nanocode_platform::spawn_task(async move {
        while pending.changed().await.is_ok() {
            let title = pending.borrow_and_update();
            if let Err(error) =
                crate::rex::run(&["window", "rename", "--session", &block, "--", &title]).await
            {
                drop(tx.send(AppEvent::Notice(
                    NoticeLevel::Warning,
                    format!("Conversation renamed, but the Rex tab rename failed: {error}"),
                )));
            }
        }
    });
    Some(titles)
}

impl App {
    pub(crate) fn title(&self) -> Option<&str> {
        match &self.naming {
            Some(Naming::Titled { title, .. }) => Some(title),
            _ => None,
        }
    }

    pub(crate) fn read_title(&mut self, agent: &Agent, first_prompt: Option<&String>) {
        let session = agent.session_id().to_owned();
        let timing = title_timing(self.route);
        let first_prompt = first_prompt.map(String::as_str);
        let chosen = match Naming::open(&mut self.naming, &session, first_prompt, timing) {
            Opened::Kept => return,
            Opened::Read => None,
            Opened::Choose(title) => Some(title),
        };
        let agent = agent.clone();
        let tx = self.tx.clone();
        nanocode_platform::spawn_task(async move {
            let result = match chosen {
                Some(title) => agent.set_title(SessionTitle::Chosen(title)).await,
                None => agent.title().await,
            };
            drop(tx.send(AppEvent::Title {
                session,
                update: TitleUpdate::Read(result),
            }));
        });
    }

    pub(crate) fn name_session(&mut self, agent: &Agent, prompt: &str) {
        let timing = title_timing(self.route);
        if let Some(naming) = self.naming.as_mut()
            && let Some(prompt) = naming.prompted(agent.session_id(), prompt, timing)
        {
            self.generate_title(agent.clone(), prompt);
        }
    }

    pub(crate) fn name_settled_session(&mut self) {
        if !matches!(self.naming, Some(Naming::Waiting { .. })) || self.answering() {
            return;
        }
        if let (Some(agent), Some(naming)) = (self.agent.clone(), self.naming.as_mut())
            && let Some(prompt) = naming.settled(agent.session_id())
        {
            self.generate_title(agent, prompt);
        }
    }

    fn generate_title(&self, agent: Agent, prompt: String) {
        let session = agent.session_id().to_owned();
        let route = self.route;
        let model = title_model(&self.model, route);
        let tx = self.tx.clone();
        nanocode_platform::spawn_task(async move {
            let result = match title_of(&agent, prompt, model, route).await {
                Ok(Some(title)) => agent.set_title(SessionTitle::Generated(title)).await,
                outcome => outcome,
            };
            drop(tx.send(AppEvent::Title {
                session,
                update: TitleUpdate::Generated(result),
            }));
        });
    }

    pub(crate) fn rename(&mut self, title: &str) {
        let Some(agent) = self.agent.clone() else {
            self.flash("the agent is still starting");
            return;
        };
        let title = title.trim().to_owned();
        if title.is_empty() && !self.session_started {
            self.flash("nothing to name yet: /rename <title>");
            return;
        }
        if title.is_empty() {
            self.flash("naming the session…");
        }
        let session = agent.session_id().to_owned();
        let route = self.route;
        let model = title_model(&self.model, route);
        let tx = self.tx.clone();
        nanocode_platform::spawn_task(async move {
            let result = async {
                let title = if title.is_empty() {
                    let transcript = agent
                        .transcript()
                        .await?
                        .iter()
                        .map(|message| match message.role() {
                            PromptMessageRole::User => format!("User: {}", message.content()),
                            PromptMessageRole::Assistant => {
                                format!("Assistant: {}", message.content())
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("\n\n");
                    title_of(&agent, transcript, model, route).await?
                } else {
                    Some(title)
                };
                match title {
                    Some(title) => agent.set_title(SessionTitle::Chosen(title)).await,
                    None => Ok(None),
                }
            }
            .await
            .map_err(|error| error.to_string());
            drop(tx.send(AppEvent::Title {
                session,
                update: TitleUpdate::Renamed(result),
            }));
        });
    }

    pub(crate) fn title_update(&mut self, session: &str, update: TitleUpdate) {
        if self
            .naming
            .as_ref()
            .is_none_or(|naming| naming.session() != Some(session))
        {
            return;
        }
        let Some(previous) = self.naming.take() else {
            return;
        };
        let titled = matches!(
            update,
            TitleUpdate::Read(Ok(Some(_)))
                | TitleUpdate::Generated(Ok(Some(_)))
                | TitleUpdate::Renamed(Ok(Some(_)))
        );
        let updated = previous.updated(update);
        self.naming = Some(updated.naming);
        if let Some(notice) = updated.notice {
            self.flash(notice);
        }
        if titled
            && let (Some(titles), Some(title)) = (&self.rex_tab_titles, self.title())
            && titles.send(title.to_owned()).is_err()
        {
            self.flash("Conversation renamed, but the Rex tab writer stopped");
        }
        if let (Some(prompt), Some(agent)) = (updated.held_prompt, self.agent.clone())
            && self.naming.as_ref().and_then(Naming::session) == Some(agent.session_id())
        {
            self.name_session(&agent, &prompt);
        }
    }
}
