use std::{path::PathBuf, sync::Arc, time::Duration};

use nanocode::claude::transport::{
    HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport,
};
use nanocode_http::StatusCode;
use nanocode_sync::Atom;
use serde_json::{Value, json};

use super::{OpenOptions, Session, SessionSettings};
use crate::host::EmbedClients;

pub(super) type Outcome<T = ()> = std::result::Result<T, String>;

pub(super) struct Script {
    replies: Atom<Vec<(String, String)>>,
    raw: Atom<Vec<String>>,
}

impl Script {
    fn text(&self, key: &str, text: &str) {
        let mut planned = Some((key.to_owned(), reply(&[text_block(text)])));
        self.replies
            .update(|replies| replies.extend(planned.take()));
    }

    fn unanswered(&self) -> Outcome {
        match self
            .replies
            .read(|replies| replies.first().map(|(key, _)| key.clone()))
        {
            Some(key) => Err(format!("the model was never asked {key:?}")),
            None => Ok(()),
        }
    }

    pub(super) fn last_body(&self) -> Option<String> {
        self.raw.read(|raw| raw.last().cloned())
    }
}

struct Transport(Arc<Script>);

impl HttpTransport for Transport {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let raw = request.body.to_string();
            let sent: Value = serde_json::from_str(&raw).unwrap_or_default();
            let keys: Vec<String> = sent["messages"]
                .as_array()
                .and_then(|messages| messages.last())
                .filter(|message| message["role"] == "user")
                .and_then(|message| message["content"].as_array())
                .map(|blocks| {
                    blocks
                        .iter()
                        .filter_map(|block| block["text"].as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let planned = self.0.replies.update(|replies| {
                let at = replies
                    .iter()
                    .position(|(key, _)| keys.iter().any(|sent| sent.starts_with(key.as_str())))?;
                Some(replies.remove(at).1)
            });
            if planned.is_some() {
                let mut raw = Some(raw);
                self.0.raw.update(|bodies| bodies.extend(raw.take()));
            }
            let body = planned.unwrap_or_else(|| reply(&[]));
            let mut headers = nanocode_http::types::HeaderMap::new();
            headers.insert(
                nanocode_http::types::header::CONTENT_TYPE,
                nanocode_http::types::HeaderValue::from_static("text/event-stream"),
            );
            headers.insert(
                "request-id",
                nanocode_http::types::HeaderValue::from_static("req_embedded"),
            );
            Ok(HttpResponse::new(
                StatusCode::OK,
                headers,
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

fn text_block(text: &str) -> (Value, Value) {
    (
        json!({"type": "text", "text": ""}),
        json!({"type": "text_delta", "text": text}),
    )
}

fn reply(blocks: &[(Value, Value)]) -> String {
    let mut events = vec![json!({"type": "message_start", "message": {
        "id": "msg_embedded", "type": "message", "role": "assistant",
        "model": "claude-sonnet-4-6", "content": [], "stop_reason": null,
        "usage": {"input_tokens": 100, "output_tokens": 1},
    }})];
    for (index, (block, delta)) in blocks.iter().enumerate() {
        events.push(json!({"type": "content_block_start", "index": index, "content_block": block}));
        events.push(json!({"type": "content_block_delta", "index": index, "delta": delta}));
        events.push(json!({"type": "content_block_stop", "index": index}));
    }
    events.push(json!({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"output_tokens": 10},
    }));
    events.push(json!({"type": "message_stop"}));
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap_or("")
            )
        })
        .collect()
}

pub(super) struct Home {
    pub(super) root: PathBuf,
    workspace: PathBuf,
    pub(super) script: Arc<Script>,
}

impl Home {
    pub(super) fn new(label: &str) -> Outcome<Self> {
        let root = std::env::temp_dir().join(format!(
            "nanocode-embedded-{label}-{}",
            nanocode_platform::uuid_v4()
        ));
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).map_err(|e| e.to_string())?;
        Ok(Self {
            root,
            workspace,
            script: Arc::new(Script {
                replies: Atom::new(Vec::new()),
                raw: Atom::new(Vec::new()),
            }),
        })
    }

    pub(super) fn options(&self, resume: Option<&str>) -> OpenOptions {
        OpenOptions {
            home: self.root.join("home"),
            cwd: self.workspace.display().to_string(),
            harness: "claude".into(),
            model: "claude-sonnet-4-6".into(),
            auth_mode: Some("api-key".into()),
            resume_session_id: resume.map(str::to_owned),
            env: [("ANTHROPIC_API_KEY".to_owned(), "sk-ant-embedded".to_owned())].into(),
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

    pub(super) async fn open_with(&self, options: OpenOptions) -> Outcome<Session> {
        let client = nanocode::ClaudeClient::messages_api(
            "http://model.embedded/v1",
            "sk-ant-embedded",
            Duration::from_secs(10),
            Duration::from_secs(600),
        )
        .map_err(|e| e.to_string())?
        .with_transport(Transport(Arc::clone(&self.script)));
        let clients = EmbedClients::default().claude(move || client.clone());
        Session::open_with_clients(options, clients)
            .await
            .map_err(|e| e.to_string())
    }

    async fn turn(&self, session: &mut Session, prompt: &str) -> Outcome {
        let turn = session
            .start(prompt.into(), prompt.into(), None, None)
            .await
            .map_err(|e| format!("{prompt}: {e}"))?;
        turn.result().await.map_err(|e| format!("{prompt}: {e}"))?;
        self.script.unanswered()
    }

    pub(super) async fn answer(
        &self,
        session: &mut Session,
        prompt: &str,
        answer: &str,
    ) -> Outcome {
        self.script.text(prompt, answer);
        self.turn(session, prompt).await
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

pub(super) fn block_on<T>(work: impl std::future::Future<Output = T>) -> T {
    nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime")
        .block_on(work)
}
