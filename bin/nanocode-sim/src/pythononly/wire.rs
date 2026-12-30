use nanocode::{
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    http::{BoxFuture, Error, Layer, Next, Request, Response, Sender},
};
use nanocode_sync::Atom;
use serde_json::{Value, json};
use std::sync::Arc;

use super::{CLAUDE_MODEL, GEMINI, Harness, PROBE};
use crate::steercarry::event_stream;

#[derive(Clone)]
pub(super) struct Script {
    pub(super) harness: Harness,
    pub(super) bodies: Arc<Atom<Vec<Arc<str>>>>,
}

impl Script {
    fn reply(&self, body: &str) -> String {
        let n = self.bodies.update(|bodies| {
            bodies.push(Arc::from(body));
            bodies.len()
        });
        let call = match n {
            3 if self.harness == Harness::NativeSearch => Some(("tool_search", json!({}))),
            1 | 3 => Some((PROBE, json!({}))),
            4 => Some((
                "python",
                json!({
                    "description": "Capture screen and echo value", "code":"tools.mcp__cua_repl__js()\nprint(tools.mcp__stub__echo(x=42))"
                }),
            )),
            _ => None,
        };
        match self.harness {
            Harness::Claude | Harness::Pi => anthropic(n, call),
            Harness::Codex | Harness::NativeSearch => responses(n, call),
            Harness::Antigravity => gemini(call),
        }
    }
}

pub(crate) fn anthropic(n: usize, call: Option<(&str, Value)>) -> String {
    let (block, delta, stop) = match call {
        Some((name, args)) => (
            json!({"type":"tool_use","id":format!("toolu_probe{n}"),"name":name,"input":{}}),
            json!({"type":"input_json_delta","partial_json":args.to_string()}),
            "tool_use",
        ),
        None => (
            json!({"type":"text","text":""}),
            json!({"type":"text_delta","text":"done"}),
            "end_turn",
        ),
    };
    crate::server::events(
        CLAUDE_MODEL,
        &format!("probe{n}"),
        &block,
        Some(delta),
        stop,
    )
}

pub(crate) fn gemini(call: Option<(&str, Value)>) -> String {
    let part = match call {
        Some((name, args)) => json!({"functionCall":{"name":name,"args":args}}),
        None => json!({"text":"done"}),
    };
    let chunk = json!({
        "candidates":[{"content":{"role":"model","parts":[part]},"finishReason":"STOP"}],
        "usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2},
        "modelVersion": GEMINI,
    });
    format!("data: {chunk}\n\n")
}

pub(crate) fn responses(n: usize, call: Option<(&str, Value)>) -> String {
    let id = format!("resp_probe{n}");
    let item = match call {
        Some(("tool_search", args)) => json!({
            "type":"tool_search_call", "id":format!("ts_probe{n}"), "execution":"client",
            "call_id":format!("call_probe{n}"), "arguments":args,
        }),
        Some((name, args)) => json!({
            "type":"function_call", "id":format!("fc_probe{n}"),
            "call_id":format!("call_probe{n}"),"name":name,"arguments":args.to_string(),
        }),
        None => json!({
            "type":"message", "id":format!("msg_probe{n}"),"role":"assistant",
            "content":[{"type":"output_text","text":"done"}],
        }),
    };
    [
        json!({"type": "response.created", "response": {"id": id}}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
        json!({"type": "response.completed", "response": {"id": id, "status": "completed",
            "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
    ]
    .iter()
    .map(|event| {
        format!(
            "event: {}\ndata: {event}\n\n",
            event["type"].as_str().unwrap_or_default()
        )
    })
    .collect()
}

impl HttpTransport for Script {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        let reply = self.reply(&request.body);
        Box::pin(async move {
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl Sender for Script {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            let bytes = request.body.collect().await?;
            let reply = self.reply(&String::from_utf8_lossy(&bytes));
            Ok(Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl Layer for Script {
    fn send<'a>(&'a self, request: Request, _: Next<'a>) -> BoxFuture<'a, Result<Response, Error>> {
        Sender::send(self, request)
    }
}
