use std::sync::Arc;

use nanocode::{CustomModel, Model, ModelSelection, Nanocode, Thinking};
use nanocode_backend_codex::client::transport::translate_for_sim;
use nanocode_http::layer::{BoxFuture, Error as HttpError, Request, Response};
use nanocode_http::types::StatusCode;
use nanocode_sync::Atom;
use serde_json::{Value, json};

use super::NamingMutation;
use crate::{
    executor::{Clock, Ended},
    host,
    sqlstore::SimSql,
    steercarry::{epoch, event_stream},
};

const MODEL: &str = "offline";
const TITLE: &str = "Local engine sessions";
const PROMPT: &str = "explain how local sessions get their names";

struct TitleWire(Arc<Atom<Vec<Value>>>);

fn title_stream() -> String {
    let title = json!({"title": TITLE}).to_string();
    [
        json!({"type": "response.created", "response": {"id": "resp_title"}}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": {
            "type": "message", "id": "msg_title", "role": "assistant",
            "content": [{"type": "output_text", "text": title}],
        }}),
        json!({"type": "response.completed", "response": {
            "id": "resp_title", "status": "completed",
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }}),
    ]
    .iter()
    .map(|event| format!("data: {event}\n\n"))
    .collect()
}

impl nanocode::http::Layer for TitleWire {
    fn send<'a>(
        &'a self,
        request: Request,
        _next: nanocode::http::Next<'a>,
    ) -> BoxFuture<'a, Result<Response, HttpError>> {
        Box::pin(async move {
            let bytes = request.body.collect().await?;
            let body: Value = serde_json::from_slice(&bytes)
                .map_err(|error| HttpError::new(format!("invalid title request: {error}")))?;
            self.0.update(|bodies| bodies.push(body.clone()));
            Ok(Response::new(
                StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(title_stream().into_bytes())
                })),
            ))
        })
    }
}

async fn title_efforts(kv: &SimSql) -> Result<Vec<Value>, String> {
    use nanocode::codex::{OpenAiAuth, transport::ResponsesTransport};

    let model = Model::Custom(CustomModel::new(MODEL));
    let bodies = Arc::new(Atom::new(Vec::new()));
    let openai = nanocode::OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
        .api_base_url("http://offline.sim/v1")
        .transport(ResponsesTransport::Https)
        .http_layer(TitleWire(Arc::clone(&bodies)))
        .model(model)
        .store(false)
        .build()
        .map_err(|error| error.to_string())?;
    let store = nanocode::session_store(kv.store()).map_err(|error| format!("store: {error}"))?;
    let runtime = Nanocode::builder(crate::context())
        .durability(store)
        .workspace(std::env::temp_dir())
        .without_cua()
        .runner_management(false)
        .openai(nanocode::CodexHarness::new(openai))
        .build()
        .map_err(|error| error.to_string())?;
    let (agent, events) = runtime
        .spawn()
        .backend::<nanocode::Codex>()
        .model(model)
        .build()
        .await
        .map_err(|error| format!("spawn: {error}"))?;
    drop(events);
    let selection = ModelSelection::Codex(model);
    let by_default = agent
        .generate_title_with_model(PROMPT, selection.clone())
        .await;
    let quiet = agent
        .generate_title_with_thinking(PROMPT, selection, Thinking::None)
        .await;
    for title in [by_default, quiet] {
        let title = title.map_err(|error| format!("title: {error}"))?;
        if title.as_deref() != Some(TITLE) {
            return Err(format!("the title answer {TITLE:?} was read as {title:?}"));
        }
    }
    bodies.read(|bodies| {
        bodies
            .iter()
            .map(|body| {
                translate_for_sim(body, model)
                    .map(|chat| chat["reasoning_effort"].clone())
                    .map_err(|error| format!("chat translation: {error}"))
            })
            .collect()
    })
}

pub(super) fn check(seed: u64, mutation: NamingMutation) -> Result<(), String> {
    use nanocode_backend_codex::sim::{Mutation, mutate};

    let clock = Clock::new();
    let kv = SimSql::open(seed, &clock);
    mutate(match mutation {
        NamingMutation::IgnoreTitleThinking => Mutation::TitleThinkingIgnored,
        _ => Mutation::None,
    });
    let ended = host::entered(seed, &clock, || {
        epoch(seed, &clock, "title thinking", title_efforts(&kv))
    });
    mutate(Mutation::None);
    let efforts = match ended {
        (Ended::Finished, Some(efforts)) => efforts?,
        (ended, _) => return Err(format!("title thinking: ended {ended:?} without a result")),
    };
    let wanted = [Thinking::Low.as_str(), Thinking::None.as_str()];
    if efforts != wanted {
        return Err(format!("titles asked for {efforts:?}, not {wanted:?}"));
    }
    Ok(())
}
