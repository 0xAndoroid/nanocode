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

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use nanocode::pi::{OpenAiEndpoint, PiHarness, ProviderKind};
    use nanocode_http::{
        StatusCode,
        layer::{BoxFuture, Error as HttpError, Request, Response, Sender},
    };
    use nanocode_sync::{Atom, stream};
    use serde_json::{Value, json};

    use super::{Rewind, RewindError, rewind, turns};
    use crate::{
        embedded::{Error, OpenOptions, Session, SessionSettings},
        host::EmbedClients,
    };

    type Outcome<T = ()> = Result<T, String>;

    struct PiScript {
        bodies: Atom<Vec<Value>>,
    }

    impl Sender for PiScript {
        fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
            Box::pin(async move {
                let body: Value = request
                    .body
                    .as_bytes()
                    .and_then(|bytes| serde_json::from_slice(bytes).ok())
                    .unwrap_or_default();
                let mut sent = Some(body);
                self.bodies.update(|bodies| bodies.extend(sent.take()));
                let delta = json!({"type": "response.output_text.delta", "delta": "pi-answer"});
                let done =
                    json!({"type": "response.completed", "response": {"status": "completed"}});
                let payload = format!("data: {delta}\n\ndata: {done}\n\n");
                Ok(Response::new(
                    StatusCode::OK,
                    Default::default(),
                    Box::pin(stream::once(async move { Ok(payload.into_bytes()) })),
                ))
            })
        }
    }

    struct PiHome {
        root: PathBuf,
        workspace: PathBuf,
        script: Arc<PiScript>,
    }

    impl PiHome {
        fn new(label: &str) -> Outcome<Self> {
            let root = std::env::temp_dir().join(format!(
                "nanocode-embedded-{label}-{}",
                nanocode_platform::uuid_v4()
            ));
            let workspace = root.join("workspace");
            std::fs::create_dir_all(&workspace).map_err(|e| e.to_string())?;
            Ok(Self {
                root,
                workspace,
                script: Arc::new(PiScript {
                    bodies: Atom::new(Vec::new()),
                }),
            })
        }

        fn options(&self, resume: Option<&str>) -> OpenOptions {
            OpenOptions {
                home: self.root.join("home"),
                cwd: self.workspace.display().to_string(),
                harness: "pi".into(),
                model: "gpt-5.4".into(),
                provider: Some("openai".into()),
                auth_mode: Some("api-key".into()),
                resume_session_id: resume.map(str::to_owned),
                env: [("OPENAI_API_KEY".to_owned(), "sk-pi-embedded".to_owned())].into(),
                environment: vec![("HOME".into(), self.root.clone().into())],
                policy: Some(Arc::new(|_, _| Ok(()))),
                settings: SessionSettings {
                    no_subagents: Some(true),
                    load_project_instructions: Some(false),
                    load_user_settings: Some(false),
                    ..SessionSettings::default()
                },
                ..OpenOptions::default()
            }
        }

        async fn open(&self, resume: Option<&str>) -> Outcome<Session> {
            let mut clients = EmbedClients::default();
            clients.pi = Some(
                PiHarness::new()
                    .provider_kind(ProviderKind::OpenAi)
                    .openai(OpenAiEndpoint::default())
                    .sender(Arc::clone(&self.script) as Arc<dyn Sender>),
            );
            Session::open_with_clients(self.options(resume), clients)
                .await
                .map_err(|e| e.to_string())
        }

        async fn turn(&self, session: &mut Session, id: &str, prompt: &str) -> Outcome {
            let turn = session
                .start(prompt.into(), id.into(), None, None)
                .await
                .map_err(|e| format!("{id}: {e}"))?;
            turn.result().await.map_err(|e| format!("{id}: {e}"))?;
            Ok(())
        }

        fn last_body(&self) -> String {
            self.script
                .bodies
                .read(|bodies| bodies.last().cloned())
                .map_or_default(|body| body.to_string())
        }
    }

    impl Drop for PiHome {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn block_on<T>(work: impl std::future::Future<Output = T>) -> T {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(work)
    }

    #[test]
    fn pi_rewind_survives_reopen_and_refuses_cyber_refusal() {
        let home = PiHome::new("pi-rewind").expect("home");
        block_on(async {
            let mut session = home.open(None).await.expect("open pi session");
            let id = session.id().to_owned();
            home.turn(&mut session, "turn-a", "alpha question")
                .await
                .expect("turn-a");
            home.turn(&mut session, "turn-b", "bravo question")
                .await
                .expect("turn-b");
            home.turn(&mut session, "turn-c", "charlie question")
                .await
                .expect("turn-c");
            session
                .close(false, crate::embedded::CloseCompaction::Cancel)
                .await
                .expect("close initial session");

            let options = home.options(Some(&id));
            let live: Vec<String> = turns(&options)
                .await
                .expect("initial turns")
                .into_iter()
                .map(|turn| turn.request_id)
                .collect();
            assert_eq!(live, ["turn-a", "turn-b", "turn-c"]);

            let cyber = rewind(&options, Rewind::Refusal).await;
            assert!(
                matches!(cyber, Err(Error::Rewind(RewindError::Refused(_)))),
                "expected refusal fallback to be refused on Pi, got {cyber:?}"
            );

            let rewound = rewind(&options, Rewind::Before("turn-b".into()))
                .await
                .expect("rewind pi session");
            assert_eq!(rewound.dropped, ["turn-b", "turn-c"]);
            assert_eq!((rewound.was_latched, rewound.latched), (false, false));
            assert!(rewound.refusal.is_none());

            for (turn_id, prompt) in [("turn-d", "delta question"), ("turn-e", "echo question")] {
                let mut reopened = home.open(Some(&id)).await.expect("reopen pi session");
                home.turn(&mut reopened, turn_id, prompt)
                    .await
                    .expect("post-rewind turn");
                reopened
                    .close(false, crate::embedded::CloseCompaction::Cancel)
                    .await
                    .expect("close reopened session");
                let body = home.last_body();
                assert!(body.contains("alpha question"), "missing kept turn: {body}");
                for cut in ["bravo question", "charlie question"] {
                    assert!(!body.contains(cut), "{cut} survived Pi rewind: {body}");
                }
            }

            let live: Vec<String> = turns(&options)
                .await
                .expect("post-rewind turns")
                .into_iter()
                .map(|turn| turn.request_id)
                .collect();
            assert_eq!(live, ["turn-a", "turn-d", "turn-e"]);
        });
    }
}
