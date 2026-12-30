use std::{path::PathBuf, sync::Arc};

use nanocode::{
    Nanocode, PromptRequest, Thinking,
    pi::{Pi, PiBuilder, PiHarness, ProviderKind, host_tools},
};
use nanocode_gatelog::MemoryGates;
use nanocode_http::layer::Sender;
use nanocode_process_contracts::FileHost;
use nanocode_sys::base64::STANDARD;
use nanocode_types_core::{Prompt, UserInput};
use serde_json::{Value, json};

use crate::{
    executor::Clock,
    host,
    pi_parity::{MemFiles, MockShell},
    rng::{Rng, fnv},
};

use super::{
    CLAUDE_MODEL, GEMINI_ALIAS_MODEL, PromptCacheStats, ScriptedSseSender, anthropic_endpoint,
    anthropic_sse, google_endpoint, google_sse, open_pi_gatelog, openai_endpoint, openai_sse,
    run_sim,
};

const PDF_MIME_TYPE: &str = "application/pdf";
const PROMPT_FILE: &str = "prompt.pdf";
const READ_FILE: &str = "report.pdf";

struct PdfCase {
    model: &'static str,
    reads_pdf: bool,
}

const CASES: [PdfCase; 4] = [
    PdfCase {
        model: CLAUDE_MODEL,
        reads_pdf: true,
    },
    PdfCase {
        model: "gpt-6.2-astra",
        reads_pdf: true,
    },
    PdfCase {
        model: GEMINI_ALIAS_MODEL,
        reads_pdf: true,
    },
    PdfCase {
        model: "gemma-4-31b-it",
        reads_pdf: false,
    },
];

struct PdfData {
    prompt: String,
    read: String,
}

fn read_call_sse(kind: ProviderKind, model: &str, python_only: bool) -> String {
    let (name, arguments) = if python_only {
        (
            "python",
            json!({"description": "Read the PDF", "code": format!("print(tools.read(path='{READ_FILE}'))")}),
        )
    } else {
        ("read", json!({ "path": READ_FILE }))
    };
    match kind {
        ProviderKind::Anthropic => {
            let events = [
                json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_pdf",
                        "model": model,
                        "usage": { "input_tokens": 120, "output_tokens": 1 }
                    }
                }),
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": { "type": "tool_use", "id": "toolu_pdf", "name": name, "input": {} }
                }),
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": { "type": "input_json_delta", "partial_json": arguments.to_string() }
                }),
                json!({ "type": "content_block_stop", "index": 0 }),
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": "tool_use" },
                    "usage": { "output_tokens": 12 }
                }),
                json!({ "type": "message_stop" }),
            ];
            events
                .iter()
                .map(|event| format!("data: {event}\n\n"))
                .collect()
        }
        ProviderKind::OpenAi => {
            let call = json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "fc_pdf",
                    "call_id": "call_pdf",
                    "name": name,
                    "arguments": arguments.to_string()
                }
            });
            let completed = json!({
                "type": "response.completed",
                "response": {
                    "model": model,
                    "status": "completed",
                    "usage": {
                        "input_tokens": 100,
                        "input_tokens_details": { "cached_tokens": 0 },
                        "output_tokens": 10,
                        "output_tokens_details": { "reasoning_tokens": 0 }
                    }
                }
            });
            format!("data: {call}\n\ndata: {completed}\n\n")
        }
        ProviderKind::Google => {
            let chunk = json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{ "functionCall": { "name": name, "args": arguments } }]
                    },
                    "finishReason": "STOP"
                }],
                "usageMetadata": { "promptTokenCount": 100, "candidatesTokenCount": 15 },
                "modelVersion": model,
            });
            format!("data: {chunk}\n\n")
        }
    }
}

fn reply_sse(kind: ProviderKind, model: &str, text: &str) -> String {
    match kind {
        ProviderKind::Anthropic => anthropic_sse(model, text),
        ProviderKind::OpenAi => openai_sse(model, text),
        ProviderKind::Google => google_sse(model, None, text),
    }
}

fn harness(kind: ProviderKind, sender: Arc<dyn Sender>) -> PiHarness {
    match kind {
        ProviderKind::Anthropic => PiHarness::new()
            .anthropic(anthropic_endpoint())
            .anthropic_sender(sender),
        ProviderKind::OpenAi => PiHarness::new().openai(openai_endpoint()).sender(sender),
        ProviderKind::Google => PiHarness::new()
            .google(google_endpoint())
            .google_sender(sender),
    }
}

fn find_all(root: &Value, matches: impl Fn(&Value) -> bool) -> Vec<&Value> {
    let mut found = Vec::new();
    let mut stack = vec![root];
    while let Some(value) = stack.pop() {
        if matches(value) {
            found.push(value);
        }
        match value {
            Value::Array(items) => stack.extend(items),
            Value::Object(map) => stack.extend(map.values()),
            _ => {}
        }
    }
    found
}

fn str_at<'a>(value: &'a Value, pointer: &str) -> Option<&'a str> {
    value.pointer(pointer).and_then(Value::as_str)
}

fn prompt_scope(kind: ProviderKind, body: &Value) -> Option<&Value> {
    match kind {
        ProviderKind::Anthropic => body.pointer("/messages/0"),
        ProviderKind::OpenAi => find_all(body, |v| str_at(v, "/role") == Some("user"))
            .into_iter()
            .next(),
        ProviderKind::Google => body.pointer("/contents/0"),
    }
}

fn tool_scope(kind: ProviderKind, body: &Value) -> Option<&Value> {
    let found = match kind {
        ProviderKind::Anthropic => find_all(body, |v| str_at(v, "/type") == Some("tool_result")),
        ProviderKind::OpenAi => {
            find_all(body, |v| str_at(v, "/type") == Some("function_call_output"))
        }
        ProviderKind::Google => find_all(body, |v| v.get("functionResponse").is_some()),
    };
    found.into_iter().next()
}

fn has_native_pdf(kind: ProviderKind, scope: &Value, data: &str, name: &str) -> bool {
    let file_data = format!("data:{PDF_MIME_TYPE};base64,{data}");
    let found = match kind {
        ProviderKind::Anthropic => find_all(scope, |v| {
            str_at(v, "/type") == Some("document")
                && str_at(v, "/source/media_type") == Some(PDF_MIME_TYPE)
                && str_at(v, "/source/data") == Some(data)
                && str_at(v, "/title") == Some(name)
        }),
        ProviderKind::OpenAi => find_all(scope, |v| {
            str_at(v, "/type") == Some("input_file")
                && str_at(v, "/file_data") == Some(file_data.as_str())
                && str_at(v, "/filename") == Some(name)
        }),
        ProviderKind::Google => find_all(scope, |v| {
            str_at(v, "/inlineData/mimeType") == Some(PDF_MIME_TYPE)
                && str_at(v, "/inlineData/data") == Some(data)
        }),
    };
    !found.is_empty()
}

fn has_notice(scope: &Value, name: &str) -> bool {
    !find_all(scope, |v| {
        v.as_str()
            .is_some_and(|text| text.contains("[file omitted") && text.contains(name))
    })
    .is_empty()
}

fn has_any_pdf(scope: &Value) -> bool {
    !find_all(scope, |v| {
        str_at(v, "/inlineData/mimeType") == Some(PDF_MIME_TYPE)
            || str_at(v, "/source/media_type") == Some(PDF_MIME_TYPE)
            || str_at(v, "/type") == Some("input_file")
    })
    .is_empty()
}

fn check_file_reached(
    case: &PdfCase,
    scope: Option<&Value>,
    data: &str,
    name: &str,
    mutation: &str,
) -> Result<(), String> {
    let kind = ProviderKind::for_model(case.model);
    let scope =
        scope.ok_or_else(|| format!("{mutation}: {} request lacks a {name} scope", case.model))?;
    if case.reads_pdf && !has_native_pdf(kind, scope, data, name) {
        return Err(format!(
            "{mutation}: {} did not receive {name} as its native PDF part: {scope}",
            case.model
        ));
    }
    if !case.reads_pdf && has_any_pdf(scope) {
        return Err(format!(
            "pi_gemma_file_sent: {} cannot read PDFs but received {name}: {scope}",
            case.model
        ));
    }
    if !case.reads_pdf && !has_notice(scope, name) {
        return Err(format!(
            "{mutation}: {} received no notice naming {name}: {scope}",
            case.model
        ));
    }
    Ok(())
}

fn run_case(
    seed: u64,
    case: &PdfCase,
    data: &PdfData,
    workspace: &str,
    python_only: bool,
) -> Result<Vec<Value>, String> {
    let kind = ProviderKind::for_model(case.model);
    let clock = Clock::new();
    host::enter(seed ^ fnv(0x7064_6600, case.model.as_bytes()), &clock);
    let gates = Arc::new(MemoryGates::new());
    let pdf_bytes = STANDARD
        .decode(&data.read)
        .map_err(|error| format!("pi pdf fixture: {error}"))?;
    let prompt_file = format!("data:{PDF_MIME_TYPE};base64,{}", data.prompt);
    let workspace = PathBuf::from(workspace);
    run_sim(seed, &clock, "pi_pdf", async move {
        let sender = Arc::new(ScriptedSseSender::new(vec![
            read_call_sse(kind, case.model, python_only),
            reply_sse(kind, case.model, "pdf-done"),
        ]));
        let files = Arc::new(MemFiles::new());
        files
            .write_bytes(&workspace.join(READ_FILE), &pdf_bytes)
            .await?;
        let context = super::super::runtime::python_context(python_only.then_some(true));
        let tools = host_tools(
            workspace.clone(),
            files,
            Arc::new(MockShell),
            Arc::clone(&context),
        )
        .map_err(|error| format!("pi pdf tools: {error}"))?;
        let tools = if python_only {
            tools.code_mode_host(crate::simpython::SimPythonHost::code_only())
        } else {
            tools
        };
        let harness = harness(kind, Arc::clone(&sender) as Arc<dyn Sender>)
            .workspace(workspace.clone())
            .tools(tools);
        let runtime = Nanocode::builder(context)
            .runner_management(false)
            .thinking(Thinking::Low)
            .workspace(workspace)
            .gates(open_pi_gatelog(&gates))
            .pi(harness)
            .for_backend::<Pi>()
            .model(case.model.to_owned())
            .build()
            .map_err(|error| format!("pi pdf runtime: {error}"))?;
        let (agent, _events) = runtime
            .spawn()
            .build()
            .await
            .map_err(|error| format!("pi pdf spawn: {error}"))?;
        let prompt = Prompt::content([
            UserInput::Text {
                text: "read both documents".to_owned(),
            },
            UserInput::File {
                file_data: prompt_file,
                filename: Some(PROMPT_FILE.to_owned()),
            },
        ]);
        let result = agent
            .prompt(PromptRequest::new(prompt).request_id("pi-pdf-t1"))
            .await
            .map_err(|error| format!("pi pdf prompt: {error}"))?
            .result()
            .await
            .map_err(|error| format!("pi pdf result: {error}"))?;
        agent.shutdown().await.map_err(|error| error.to_string())?;
        if result.final_message != "pdf-done" {
            return Err(format!(
                "pi pdf {} unexpected reply: {:?}",
                case.model, result.final_message
            ));
        }
        Ok(sender.captured())
    })
}

pub(super) fn check_pdf_reaches_wire(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed ^ 0x7064_6601, "pi_pdf");
    let data = PdfData {
        prompt: STANDARD.encode(format!("%PDF-1.7\n% prompt {:016x}\n", rng.draw())),
        read: STANDARD.encode(format!("%PDF-1.7\n% read {:016x}\n", rng.draw())),
    };
    for (case, python_only) in CASES
        .iter()
        .flat_map(|case| [true, false].map(|python_only| (case, python_only)))
    {
        let workspace = format!("/workspace/pi-pdf-{seed}");
        let bodies = run_case(seed, case, &data, &workspace, python_only)?;
        let [first, second] = bodies.as_slice() else {
            return Err(format!(
                "pi pdf {}: expected 2 requests, got {}",
                case.model,
                bodies.len()
            ));
        };
        let kind = ProviderKind::for_model(case.model);
        for body in [first, second] {
            check_file_reached(
                case,
                prompt_scope(kind, body),
                &data.prompt,
                PROMPT_FILE,
                "pi_prompt_file_dropped",
            )?;
        }
        check_file_reached(
            case,
            tool_scope(kind, second),
            &data.read,
            READ_FILE,
            "pi_tool_file_dropped",
        )?;
        *digest = fnv(*digest, second.to_string().as_bytes());
        stats.pi_checks += 1;
    }
    Ok(())
}

pub(super) fn check_pdf_estimate(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    use nanocode_backend_pi::{PiContent, PiMessage, estimate_model_messages_tokens};

    let mut rng = Rng::derive(seed ^ 0x7064_6602, "pi_pdf_estimate");
    let mut pdf = b"%PDF-1.7\n1 0 obj << /Type /Page >> endobj\nstream\n".to_vec();
    while pdf.len() < 1 << 20 {
        pdf.extend_from_slice(&rng.draw().to_le_bytes());
    }
    let data = STANDARD.encode(&pdf);
    let messages = [PiMessage::User {
        content: vec![
            PiContent::Text {
                text: "read the scan".to_owned(),
            },
            PiContent::File {
                mime_type: PDF_MIME_TYPE.to_owned(),
                data: data.clone(),
                filename: Some("scan.pdf".to_owned()),
            },
        ],
    }];
    let by_length = u64::try_from(data.len() / 4).unwrap_or(u64::MAX);
    let gemma = estimate_model_messages_tokens("gemma-4-31b-it", &messages);
    let claude = estimate_model_messages_tokens(CLAUDE_MODEL, &messages);
    if gemma.saturating_mul(1000) > by_length {
        return Err(format!(
            "pi pdf estimate (pi_gemma_file_estimated): gemma receives a notice for a {} byte PDF but it estimated {gemma} tokens",
            data.len()
        ));
    }
    if claude <= gemma || claude.saturating_mul(10) > by_length {
        return Err(format!(
            "pi pdf estimate (pi_file_estimated_by_length): a one-page {} byte PDF estimated {claude} tokens",
            data.len()
        ));
    }
    *digest = fnv(*digest, &gemma.to_le_bytes());
    *digest = fnv(*digest, &claude.to_le_bytes());
    stats.pi_checks += 1;
    Ok(())
}
