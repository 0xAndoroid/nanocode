use std::{
    sync::Arc,
    sync::atomic::{AtomicU64, Ordering},
};

use nanocode::{Nanocode, PromptRequest, backend::Prompt};
use nanocode_backend_codex::{
    builtin_tools::{ImageGenerationConfig, image_generation::ImageGenerationHandler},
    client::{Model, OpenAiAuth, transport::ResponsesTransport},
    sim::{Mutation, mutate},
};
use nanocode_http::{
    layer::{BoxFuture, Error, Layer, Next, Request, Response, origin},
    types::{HeaderMap, StatusCode},
};
use nanocode_sync::Atom;
use nanocode_types_core::UserInput;
use serde_json::json;

use super::HarnessBisectMutation;
use crate::{
    executor::{Clock, Ended},
    host,
    sqlstore::SimSql,
    steercarry::{epoch, event_stream},
};

const GENERATE: &str = "0190f5a2-7c1e-7000-8000-0000005ee7c0";
const EDIT: &str = "0190f5a2-7c1e-7000-8000-0000005ee7c1";

#[derive(Default)]
struct Wire {
    calls: AtomicU64,
    seen: Atom<Vec<(String, Option<Arc<str>>)>>,
}

struct ImageLayer(Arc<Wire>);

impl Layer for ImageLayer {
    fn send<'a>(
        &'a self,
        request: Request,
        _next: Next<'a>,
    ) -> BoxFuture<'a, Result<Response, Error>> {
        Box::pin(async move {
            if let Some(endpoint) = request
                .url
                .split_once("/images/")
                .map(|(_, endpoint)| endpoint)
            {
                self.0
                    .seen
                    .update(|seen| seen.push((endpoint.to_owned(), origin::session())));
                return Ok(reply(
                    HeaderMap::new(),
                    r#"{"data":[{"file_id":"file-sim-output"}]}"#.to_owned(),
                ));
            }
            let call = self.0.calls.fetch_add(1, Ordering::AcqRel);
            let id = format!("resp_image_origin_{call}");
            let item = match call {
                0 => exec(r#"tools.image_gen__imagegen(prompt="generate")"#),
                2 => exec(
                    r#"tools.image_gen__imagegen(prompt="edit", num_last_images_to_include=1)"#,
                ),
                _ => json!({
                    "type": "message",
                    "id": format!("msg_image_origin_{call}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                }),
            };
            let sse = [
                json!({"type": "response.created", "response": {"id": id}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({
                    "type": "response.completed",
                    "response": {
                        "id": id,
                        "status": "completed",
                        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                    },
                }),
            ]
            .iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect();
            Ok(reply(event_stream(), sse))
        })
    }
}

fn exec(input: &str) -> serde_json::Value {
    json!({
        "type": "function_call",
        "id": "fc_image_origin",
        "call_id": "call_image_origin",
        "name": "python",
        "arguments": json!({"description": "Request an image", "code": input}).to_string(),
    })
}

fn reply(headers: HeaderMap, body: String) -> Response {
    Response::new(
        StatusCode::OK,
        headers,
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

async fn check(kv: &SimSql) -> Result<(), String> {
    let wire = Arc::new(Wire::default());
    let openai = nanocode::OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
        .api_base_url("http://model.sim/v1")
        .transport(ResponsesTransport::Https)
        .http_layer(ImageLayer(Arc::clone(&wire)))
        .model(Model::Luna)
        .store(false)
        .build()
        .map_err(|error| error.to_string())?;
    let store = nanocode::session_store(kv.store()).map_err(|error| error.to_string())?;
    let image = ImageGenerationHandler::with_client(
        ImageGenerationConfig {
            api_base_url: "http://model.sim/v1".to_owned(),
            auth: OpenAiAuth::api_key("sk-sim"),
            save_root: std::env::temp_dir(),
            http_layer: Some(Arc::new(ImageLayer(Arc::clone(&wire)))),
        },
        nanocode_http::client(),
    );
    let tools = nanocode_tool_host::Tools::builder()
        .without_defaults()
        .tool(image)
        .code_mode_host(crate::simpython::SimPythonHost::code_only())
        .build()
        .map_err(|error| error.to_string())?;
    let runtime = Nanocode::builder(crate::context())
        .tools(tools)
        .durability(store)
        .workspace(std::env::temp_dir())
        .without_cua()
        .runner_management(false)
        .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| false))
        .build()
        .map_err(|error| error.to_string())?;
    let edit = Prompt::content([
        UserInput::Text {
            text: "Edit the image".to_owned(),
        },
        UserInput::ImageFile {
            file_id: "file-sim-input".to_owned(),
            detail: None,
        },
    ]);
    for (session, prompt) in [(GENERATE, Prompt::new("Generate an image")), (EDIT, edit)] {
        let (agent, events) = runtime
            .spawn()
            .session_id(session)
            .backend::<nanocode::Codex>()
            .model(Model::Luna)
            .build()
            .await
            .map_err(|error| error.to_string())?;
        drop(events);
        agent
            .prompt(PromptRequest::new(prompt))
            .await
            .map_err(|error| error.to_string())?
            .result()
            .await
            .map_err(|error| error.to_string())?;
    }
    let seen = wire.seen.get();
    if seen.len() != 2 {
        return Err(format!("expected two image requests, saw {seen:?}"));
    }
    for ((path, session), (expected_path, expected_session)) in seen
        .iter()
        .zip([("generations", GENERATE), ("edits", EDIT)])
    {
        if path != expected_path || session.as_deref() != Some(expected_session) {
            return Err(format!(
                "expected image {expected_path} from {expected_session}, saw {seen:?}"
            ));
        }
    }
    Ok(())
}

pub(super) fn verify(seed: u64, mutation: HarnessBisectMutation) -> Result<(), String> {
    let clock = Clock::new();
    let kv = SimSql::open(seed, &clock);
    if mutation == HarnessBisectMutation::CodexImageOriginMissing {
        mutate(Mutation::ImageOriginMissing);
    }
    let result = host::entered(seed, &clock, || {
        epoch(seed, &clock, "codex image origin", check(&kv))
    });
    mutate(Mutation::None);
    match result {
        (Ended::Finished, Some(result)) => result,
        (ended, _) => Err(format!(
            "codex image origin: ended {ended:?} without a result"
        )),
    }
}
