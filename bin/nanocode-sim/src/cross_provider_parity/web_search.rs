use std::sync::Arc;

use nanocode_backend_codex::builtin_tools::{chatgpt_web_search_tool, web_search_tool};
use nanocode_tool_host::{Tool, ToolInput};
use serde_json::{Value, json};

use super::{ScriptedCodexHostTransport, ScriptedCodexSender, ToolContext, openai_sse};

const ENDPOINT: &str = "https://search.invalid/v1";
const ANSWER: &str = "A partial answer.";

pub(super) async fn check() -> Result<(), String> {
    let mut failures = Vec::new();
    for streaming in [false, true] {
        for reason in ["max_output_tokens", "content_filter"] {
            let response = json!({
                "status": "incomplete",
                "incomplete_details": {"reason": reason},
                "output": [{
                    "type": "message",
                    "content": [{"type": "output_text", "text": ANSWER}]
                }]
            });
            let body = if streaming {
                openai_sse(&[json!({"type": "response.incomplete", "response": response})])
            } else {
                response.to_string()
            };
            let sender = ScriptedCodexSender::new(vec![body]);
            let transport = Arc::new(ScriptedCodexHostTransport(Arc::new(sender)));
            let tool = if streaming {
                chatgpt_web_search_tool(ENDPOINT, transport)
            } else {
                web_search_tool(ENDPOINT, None, transport)
            };
            let input =
                serde_json::value::to_raw_value(&Value::Null).map_err(|error| error.to_string())?;
            let context = ToolContext::new("web-search", "sim", "lookup", &[], 1000);
            let output = tool
                .execute(ToolInput::Function(input), context)
                .await
                .map_err(|error| error.to_string())?;
            let value = output.output.structured_result();
            let correct = if reason == "max_output_tokens" {
                output.success
                    && value == json!("A partial answer.\n\n(Cut off at the output limit.)")
            } else {
                !output.success && value.as_str().is_some_and(|error| error.contains(reason))
            };
            if !correct {
                failures.push(format!(
                    "web search (streaming={streaming}, {reason}): {value}"
                ));
            }
        }
    }
    if !failures.is_empty() {
        return Err(failures.join("; "));
    }
    Ok(())
}
