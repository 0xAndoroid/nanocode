use std::sync::Arc;

use nanocode::{Nanocode, PromptRequest};
use nanocode_backend_codex::client::Model;
use nanocode_http::layer::{BoxFuture, Error as HttpError, Request, Response};
use nanocode_http::types::StatusCode;
use nanocode_sync::Atom;
use serde_json::{Value, json};

use super::HarnessBisectMutation;
use crate::{
    executor::{Clock, Ended},
    host,
    sqlstore::SimSql,
    steercarry::{epoch, event_stream},
};

struct CodexToolWire(Arc<Atom<Option<Value>>>);

impl nanocode::http::Layer for CodexToolWire {
    fn send<'a>(
        &'a self,
        request: Request,
        _next: nanocode::http::Next<'a>,
    ) -> BoxFuture<'a, Result<Response, HttpError>> {
        Box::pin(async move {
            let bytes = request.body.collect().await?;
            let body = serde_json::from_slice(&bytes)
                .map_err(|error| HttpError::new(format!("invalid Codex request: {error}")))?;
            self.0.set(Some(body));
            let events = [
                json!({"type": "response.created", "response": {"id": "resp_direct"}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": {
                    "type": "message", "id": "msg_direct", "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                }}),
                json!({"type": "response.completed", "response": {
                    "id": "resp_direct", "status": "completed",
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                }}),
            ];
            let sse: String = events
                .iter()
                .map(|event| format!("data: {event}\n\n"))
                .collect();
            Ok(Response::new(
                StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

async fn codex_tools_on_wire(kv: &SimSql, direct: bool) -> Result<Vec<Value>, String> {
    use nanocode::codex::{OpenAiAuth, transport::ResponsesTransport};

    let body = Arc::new(Atom::new(None));
    let openai = nanocode::OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
        .api_base_url("http://codex-direct.sim")
        .transport(ResponsesTransport::Https)
        .http_layer(CodexToolWire(Arc::clone(&body)))
        .model(Model::Astra63)
        .store(false)
        .build()
        .map_err(|error| error.to_string())?;
    let store = nanocode::session_store(kv.store()).map_err(|error| format!("store: {error}"))?;
    let runtime = Nanocode::builder()
        .durability(store)
        .workspace(std::env::temp_dir())
        .without_cua()
        .runner_management(false)
        .openai(nanocode::CodexHarness::new(openai).direct_tools_for(move |_| direct))
        .build()
        .map_err(|error| error.to_string())?;
    let (agent, events) = runtime
        .spawn()
        .backend::<nanocode::Codex>()
        .model(Model::Astra63)
        .build()
        .await
        .map_err(|error| format!("spawn: {error}"))?;
    drop(events);
    agent
        .prompt(PromptRequest::new("hi"))
        .await
        .map_err(|error| error.to_string())?
        .result()
        .await
        .map_err(|error| error.to_string())?;

    body.read(|body| {
        body.as_ref()?
            .get("input")?
            .as_array()?
            .iter()
            .find(|item| item["type"] == "additional_tools")?
            .get("tools")?
            .as_array()
            .cloned()
    })
    .ok_or_else(|| format!("Codex request (direct={direct}) had no additional_tools item"))
}

fn codex_wire_definitions(tools: &[Value]) -> impl Iterator<Item = &Value> {
    tools.iter().flat_map(|tool| {
        tool["tools"]
            .as_array()
            .map_or(std::slice::from_ref(tool), Vec::as_slice)
    })
}

async fn check_codex_direct_tools(
    kv: &SimSql,
    mutation: HarnessBisectMutation,
) -> Result<(), String> {
    let mut tools = codex_tools_on_wire(kv, true).await?;
    if mutation == HarnessBisectMutation::CodexDirectWebRunOffered {
        tools.push(json!({"type": "namespace", "name": "web", "tools": [
            {"type": "function", "name": "run", "parameters": {"type": "object"}}
        ]}));
    }
    if tools.iter().any(|tool| {
        tool["type"] == "namespace"
            && tool["name"] == "web"
            && tool["tools"].as_array().is_some_and(|children| {
                children
                    .iter()
                    .any(|child| child["type"] == "function" && child["name"] == "run")
            })
    }) {
        return Err("direct Codex request advertised the reserved web.run function".to_owned());
    }
    if !codex_wire_definitions(&tools).any(|tool| tool["name"] == "exec_command") {
        return Err("direct Codex request did not advertise exec_command".to_owned());
    }
    let code_tools = codex_tools_on_wire(kv, false).await?;
    if !codex_wire_definitions(&code_tools).any(|tool| {
        tool["name"] == "exec"
            && tool["description"]
                .as_str()
                .is_some_and(|desc| desc.contains("### `web__run`"))
    }) {
        return Err("Codex Code Mode did not advertise web search inside exec".to_owned());
    }
    Ok(())
}

pub(super) fn verify(seed: u64, mutation: HarnessBisectMutation) -> Result<(), String> {
    let clock = Clock::new();
    let kv = SimSql::open(seed, &clock);
    match host::entered(seed, &clock, || {
        epoch(
            seed,
            &clock,
            "codex direct tools",
            check_codex_direct_tools(&kv, mutation),
        )
    }) {
        (Ended::Finished, Some(result)) => result,
        (ended, _) => Err(format!(
            "codex direct tools: ended {ended:?} without a result"
        )),
    }
}
