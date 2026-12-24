use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use nanocode::{
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    gates::sim::{Mutation, mutate},
};
use nanocode_http::StatusCode;
use nanocode_sync::{Atom, Signal};
use serde_json::{Value, json};

use super::{CutAttestation, OpenOptions, Session, SessionSettings};
use crate::host::EmbedClients;

pub(super) type Outcome<T = ()> = std::result::Result<T, String>;

const SUMMARY_REQUEST: &str = "CRITICAL: Respond with TEXT ONLY";

/// Gates mutations are process-wide; every test here holds this while it
/// runs, so a mutated run never overlaps an unmutated one.
pub(super) static MUTATION: Mutex<()> = Mutex::new(());

#[derive(Clone)]
enum Planned {
    Reply(String),
    Hold(Arc<Signal>),
}

/// A scripted Messages API: each reply answers the first request whose last
/// user message has a text block starting with, or a tool result for, its key.
pub(super) struct Script {
    replies: Atom<Vec<(String, Planned)>>,
    bodies: Atom<Vec<Value>>,
    raw: Atom<Vec<String>>,
}

impl Script {
    fn plan(&self, key: &str, planned: Planned) {
        let mut planned = Some((key.to_owned(), planned));
        self.replies
            .update(|replies| replies.extend(planned.take()));
    }

    fn text(&self, key: &str, text: &str) {
        self.plan(key, Planned::Reply(reply(&[text_block(text)], "end_turn")));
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

    fn last_messages(&self) -> Vec<Value> {
        self.bodies
            .read(|bodies| bodies.last().cloned())
            .and_then(|body| body["messages"].as_array().cloned())
            .unwrap_or_default()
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
                        .filter_map(|block| {
                            block["text"]
                                .as_str()
                                .or_else(|| block["tool_use_id"].as_str())
                                .map(str::to_owned)
                        })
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
                let mut sent = Some(sent);
                self.0.bodies.update(|bodies| bodies.extend(sent.take()));
                let mut raw = Some(raw);
                self.0.raw.update(|bodies| bodies.extend(raw.take()));
            }
            let body = match planned {
                Some(Planned::Reply(body)) => body,
                Some(Planned::Hold(entered)) => {
                    entered.fire();
                    return std::future::pending().await;
                }
                None => reply(&[], "end_turn"),
            };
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

fn read_block(id: &str, path: &Path) -> (Value, Value) {
    (
        json!({"type": "tool_use", "id": id, "name": "Read", "input": {}}),
        json!({
            "type": "input_json_delta",
            "partial_json": json!({"file_path": path}).to_string(),
        }),
    )
}

fn reply(blocks: &[(Value, Value)], stop: &str) -> String {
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
        "delta": {"stop_reason": stop},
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

/// An isolated home whose Claude sessions reach only the script.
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
        std::fs::write(workspace.join("notes.txt"), "the launch code is ORCHID-7\n")
            .map_err(|e| e.to_string())?;
        Ok(Self {
            root,
            workspace,
            script: Arc::new(Script {
                replies: Atom::new(Vec::new()),
                bodies: Atom::new(Vec::new()),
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

    async fn open(&self, resume: Option<&str>) -> Outcome<Session> {
        self.open_with(self.options(resume)).await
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

    /// A turn that reads `notes.txt` with the `Read` tool, then answers.
    async fn read(&self, session: &mut Session, prompt: &str, call: &str, answer: &str) -> Outcome {
        let path = self.workspace.join("notes.txt");
        self.script.plan(
            prompt,
            Planned::Reply(reply(&[read_block(call, &path)], "tool_use")),
        );
        self.script.text(call, answer);
        self.turn(session, prompt).await
    }

    async fn cancelled(&self, session: &mut Session, prompt: &str) -> Outcome {
        let entered = Arc::new(Signal::new());
        self.script
            .plan(prompt, Planned::Hold(Arc::clone(&entered)));
        let turn = session
            .start(prompt.into(), prompt.into(), None, None)
            .await
            .map_err(|e| format!("{prompt}: {e}"))?;
        entered.wait().await;
        turn.control()
            .cancel()
            .await
            .map_err(|e| format!("{prompt} cancel: {e}"))?;
        match turn.result().await {
            Ok(_) => Err(format!("{prompt}: a cancelled turn completed")),
            Err(_) => Ok(()),
        }
    }

    async fn resumed(&self, id: &str) -> Outcome<Vec<Value>> {
        let mut session = self.open(Some(id)).await?;
        let verified = self
            .answer(&mut session, "embedded-verify", "embedded-verified")
            .await;
        let closed = session
            .close(false, crate::embedded::CloseCompaction::Cancel)
            .await
            .map_err(|e| e.to_string());
        verified.and(closed)?;
        Ok(self.script.last_messages())
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Main's sequence on Claude: a cut after a cancelled last turn, a focused
/// compaction of the fork, a tool turn and a cancelled turn on the source,
/// the carry, and a resume of each session.
async fn carry_through_the_receipt(home: &Home) -> Outcome<(u64, Vec<Value>, Vec<Value>)> {
    let mut source = home.open(None).await?;
    let source_id = source.id().to_owned();
    home.answer(&mut source, "embedded-first", "EMBEDDED-ONE")
        .await?;
    home.read(
        &mut source,
        "embedded-tool-before",
        "toolu_before",
        "EMBEDDED-TOOL-ONE",
    )
    .await?;
    home.cancelled(&mut source, "embedded-cancelled-before")
        .await?;
    let cut = source
        .fork_with_cut()
        .await
        .map_err(|e| format!("fork_with_cut: {e}"))?;

    let mut child = home.open(Some(&cut.session_id)).await?;
    home.script.text(SUMMARY_REQUEST, "EMBEDDED-SUMMARY");
    let compaction = child
        .compact(Some("keep the launch code".into()))
        .await
        .map_err(|e| format!("compact: {e}"))?;
    match compaction.attestation {
        Ok(CutAttestation::Attested) => {}
        Ok(other) => return Err(format!("the compaction was not attested: {other:?}")),
        Err(error) => return Err(format!("attestation: {error}")),
    }
    home.script.unanswered()?;
    child
        .close(false, crate::embedded::CloseCompaction::Cancel)
        .await
        .map_err(|e| e.to_string())?;

    home.read(
        &mut source,
        "embedded-tool-after",
        "toolu_after",
        "EMBEDDED-TOOL-TWO",
    )
    .await?;
    home.cancelled(&mut source, "embedded-cancelled-after")
        .await?;
    source
        .close(false, crate::embedded::CloseCompaction::Cancel)
        .await
        .map_err(|e| e.to_string())?;

    let child = home.open(Some(&cut.session_id)).await?;
    let carried = child
        .carry_closed(&source_id, &cut.cut_token)
        .await
        .map_err(|e| format!("carry: {e}"))?;
    Ok((
        carried.carried_turns,
        home.resumed(&source_id).await?,
        home.resumed(&cut.session_id).await?,
    ))
}

pub(super) fn block_on<T>(work: impl std::future::Future<Output = T>) -> T {
    nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime")
        .block_on(work)
}

fn count(messages: &[Value], marker: &str) -> usize {
    Value::Array(messages.to_vec())
        .to_string()
        .matches(marker)
        .count()
}

#[test]
fn a_claude_fork_carries_closed_and_tool_turns_through_the_receipt() {
    let _serial = MUTATION.lock().unwrap_or_else(PoisonError::into_inner);
    let home = Home::new("claude-carry").expect("home");
    let (turns, source, resumed) =
        block_on(carry_through_the_receipt(&home)).expect("carry through the receipt");
    assert_eq!(
        turns, 3,
        "the cancelled, tool and cancelled turns after the cut"
    );

    for marker in [
        "EMBEDDED-ONE",
        "embedded-first",
        "toolu_before",
        "EMBEDDED-TOOL-ONE",
    ] {
        assert_eq!(count(&resumed, marker), 0, "{marker} survived compaction");
    }
    let order = [
        "EMBEDDED-SUMMARY",
        "embedded-cancelled-before",
        "embedded-tool-after",
        "toolu_after",
        "ORCHID-7",
        "EMBEDDED-TOOL-TWO",
        "embedded-cancelled-after",
        "embedded-verify",
    ];
    let text = Value::Array(resumed.clone()).to_string();
    let mut rest = text.as_str();
    for marker in order {
        let once = if marker == "toolu_after" { 2 } else { 1 };
        assert_eq!(count(&resumed, marker), once, "{marker} in {text}");
        rest = rest
            .split_once(marker)
            .unwrap_or_else(|| panic!("{marker} resumed out of order in {text}"))
            .1;
    }

    let from = source
        .iter()
        .position(|message| message.to_string().contains("embedded-cancelled-before"))
        .expect("the source keeps its cancelled turn");
    let tail = &source[from + 1..];
    assert!(
        resumed.ends_with(tail),
        "the fork resumes the source's suffix"
    );
    let blocks = |message: &Value| message["content"].as_array().cloned().unwrap_or_default();
    let joined = &resumed[resumed.len() - tail.len() - 1];
    assert!(
        blocks(joined).ends_with(&blocks(&source[from])),
        "the first carried message resumes as the source's"
    );
}

#[test]
fn a_cut_after_the_last_closed_turn_is_refused_at_the_fork() {
    let _serial = MUTATION.lock().unwrap_or_else(PoisonError::into_inner);
    let home = Home::new("claude-cut-at-last-close").expect("home");
    mutate(Mutation::CutAtLastClose);
    let result = block_on(carry_through_the_receipt(&home));
    mutate(Mutation::None);
    match result {
        Err(error) => assert!(
            error.contains("the fork did not capture the settled source exactly"),
            "{error}"
        ),
        Ok(_) => panic!("a cut past the cancelled turn carried"),
    }
}

#[test]
fn a_claude_fork_refuses_carry_after_a_post_cut_source_rewind() {
    let _serial = MUTATION.lock().unwrap_or_else(PoisonError::into_inner);
    let home = Home::new("claude-rewind-then-carry").expect("home");
    block_on(async {
        let mut source = home.open(None).await.expect("open source");
        let source_id = source.id().to_owned();
        home.answer(&mut source, "embedded-first", "EMBEDDED-ONE")
            .await
            .expect("first turn");
        home.answer(&mut source, "embedded-second", "EMBEDDED-TWO")
            .await
            .expect("second turn");
        let cut = source.fork_with_cut().await.expect("fork_with_cut");

        let mut child = home.open(Some(&cut.session_id)).await.expect("open child");
        home.script.text(SUMMARY_REQUEST, "EMBEDDED-SUMMARY");
        let compaction = child
            .compact(Some("keep the launch code".into()))
            .await
            .expect("compact");
        assert!(
            matches!(compaction.attestation, Ok(CutAttestation::Attested)),
            "expected attested compaction, got {:?}",
            compaction.attestation
        );
        home.script.unanswered().expect("compaction script");
        child
            .close(false, crate::embedded::CloseCompaction::Cancel)
            .await
            .expect("close child");

        home.answer(&mut source, "embedded-after-a", "EMBEDDED-A")
            .await
            .expect("after-a");
        home.answer(&mut source, "embedded-after-b", "EMBEDDED-B")
            .await
            .expect("after-b");
        source
            .close(false, crate::embedded::CloseCompaction::Cancel)
            .await
            .expect("close source");

        let rewound = super::rewind(
            &home.options(Some(&source_id)),
            super::Rewind::Before("embedded-after-b".into()),
        )
        .await
        .expect("rewind source");
        assert_eq!(rewound.dropped, ["embedded-after-b"]);

        let child = home
            .open(Some(&cut.session_id))
            .await
            .expect("reopen child");
        let carry = child.carry_closed(&source_id, &cut.cut_token).await;
        match carry {
            Err(error) => assert!(
                error
                    .to_string()
                    .contains("source rewound Claude history after the fork cut"),
                "{error}"
            ),
            Ok(carried) => panic!("carry succeeded after post-cut source rewind: {carried:?}"),
        }

        let resumed = home.resumed(&cut.session_id).await.expect("resume child");
        assert_eq!(count(&resumed, "EMBEDDED-SUMMARY"), 1);
        assert_eq!(count(&resumed, "EMBEDDED-A"), 0);
        assert_eq!(count(&resumed, "EMBEDDED-B"), 0);
    });
}
