use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

const PDF_BYTES: &str = "JVBERi0xLjQK";
const TOOL: &str = "read_pdf_for_sim";
const CAPTION: &str = "caption to preserve";
const ANSWER: &str = "continued";
const OMITTED: &str = "provider rejected the PDF";

struct PdfTool(Arc<Wire>);

impl Tool for PdfTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(TOOL, "Return a sample PDF", json!({"type": "object"}))
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        _input: ToolInput,
        _context: ToolContext<'life1>,
    ) -> Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            self.0.tool_calls.fetch_add(1, Ordering::Relaxed);
            let mut output = ToolOutput::text("");
            output.output = ToolOutputBody::Content(vec![
                ToolOutputContent::InputText {
                    text: CAPTION.to_owned(),
                },
                ToolOutputContent::InputFile {
                    file_data: format!("data:application/pdf;base64,{PDF_BYTES}"),
                    filename: Some("broken.pdf".to_owned()),
                    detail: None,
                },
            ]);
            Ok(output)
        })
    }
}

#[derive(Default)]
struct Wire {
    bodies: Atom<Vec<String>>,
    tool_calls: AtomicU32,
}

impl Wire {
    fn record(&self, body: String) -> usize {
        self.bodies.update(move |bodies| {
            bodies.push(body.clone());
            bodies.len()
        })
    }

    fn verify(&self) -> Result<(), String> {
        if self.tool_calls.load(Ordering::Relaxed) != 1 {
            return Err("the tool did not run exactly once".to_owned());
        }
        self.bodies.read(|bodies| match bodies.as_slice() {
            [first, rejected, retried, next, reopened]
                if !first.contains(PDF_BYTES)
                    && rejected.contains(PDF_BYTES)
                    && [retried, next, reopened].into_iter().all(|body| {
                        !body.contains(PDF_BYTES)
                            && body.contains(CAPTION)
                            && body.contains(OMITTED)
                    }) =>
            {
                Ok(())
            }
            _ => Err(format!(
                "expected one refused PDF and an omission on retry and reopen, got {} requests",
                bodies.len()
            )),
        })
    }
}

struct ClaudeWire(Arc<Wire>);

impl ClaudeHttpTransport for ClaudeWire {
    fn post(
        &self,
        request: ClaudeHttpRequest,
    ) -> ClaudeHttpFuture<'_, Result<ClaudeHttpResponse, ClaudeHttpError>> {
        Box::pin(async move {
            let body = request.body.as_str();
            let reject = body.contains(PDF_BYTES);
            let count = self.0.record(body.to_owned());
            let (status, body) = if reject {
                (StatusCode::BAD_REQUEST, json!({"type":"error","error":{"type":"invalid_request_error","message":"messages.2.content.0.pdf.source.base64.data: The PDF specified was not valid."}}).to_string())
            } else {
                let (block, delta, stop) = if count == 1 {
                    (
                        json!({"type":"tool_use","id":"toolu_read_pdf","name":TOOL,"input":{}}),
                        Some(json!({"type":"input_json_delta","partial_json":"{}"})),
                        "tool_use",
                    )
                } else {
                    (json!({"type":"text","text":ANSWER}), None, "end_turn")
                };
                (
                    StatusCode::OK,
                    crate::server::events(
                        "claude-opus-5-5",
                        &format!("pdf{count}"),
                        &block,
                        delta,
                        stop,
                    ),
                )
            };
            Ok(ClaudeHttpResponse::new(
                status,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

struct GeminiWire(Arc<Wire>);

impl Sender for GeminiWire {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        Box::pin(async move {
            let body = String::from_utf8_lossy(&request.body.collect().await?).into_owned();
            let reject = body.contains(PDF_BYTES);
            let count = self.0.record(body);
            if reject {
                let body = json!({"error":{"code":400,"status":"INVALID_ARGUMENT","message":"Unable to process input: the file or media data is empty, corrupted, or malformed."}}).to_string();
                return Ok(Response::new(
                    StatusCode::BAD_REQUEST,
                    nanocode_http::types::HeaderMap::new(),
                    Box::pin(nanocode_sync::stream::once(
                        async move { Ok(body.into_bytes()) },
                    )),
                ));
            }
            if count == 1 {
                return Ok(sse_response(finish_chunk(
                    vec![json!({"functionCall":{"id":"read_pdf","name":TOOL,"args":{}}})],
                    Some("STOP"),
                )));
            }
            Ok(sse_response(stop_chunk(ANSWER)))
        })
    }
}

fn runtime(kv: &SimSql, wire: &Arc<Wire>, claude: bool) -> Result<Nanocode, String> {
    let tools = nanocode::Tools::builder()
        .without_defaults()
        .tool(PdfTool(Arc::clone(wire)))
        .build()
        .map_err(|error| error.to_string())?;
    let store = nanocode::session_store(kv.store()).map_err(|error| error.to_string())?;
    let builder = Nanocode::builder(crate::context())
        .tools(tools)
        .durability(store)
        .runner_management(false)
        .workspace(std::env::temp_dir());
    if claude {
        let timeout = std::time::Duration::from_secs(30);
        let client = ClaudeClient::messages_api("http://pdf.sim/v1", "sim", timeout, timeout)
            .map_err(|error| error.to_string())?
            .with_transport(ClaudeWire(Arc::clone(wire)));
        builder
            .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true))
            .harness_model(ClaudeModel::Opus55.into())
            .build()
    } else {
        builder
            .google(agy_harness(Arc::new(GeminiWire(Arc::clone(wire)))).model("gemini-4-neon"))
            .for_backend::<Gemini>()
            .model("gemini-4-neon")
            .build()
    }
    .map_err(|error| error.to_string())
}

async fn ask(agent: &Agent, prompt: &str) -> Result<(), String> {
    let result = agent
        .prompt(PromptRequest::new(prompt))
        .await
        .map_err(|error| format!("{prompt}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{prompt}: {error}"))?;
    if result.final_message != ANSWER {
        return Err(format!(
            "{prompt}: unexpected reply {:?}",
            result.final_message
        ));
    }
    Ok(())
}

async fn check(kv: SimSql, claude: bool) -> Result<(), String> {
    let wire = Arc::new(Wire::default());
    let first = runtime(&kv, &wire, claude)?;
    let (agent, _) = first
        .spawn()
        .build()
        .await
        .map_err(|error| error.to_string())?;
    let session = agent.session_id().to_owned();
    ask(&agent, "Read the PDF").await?;
    ask(&agent, "Continue this session").await?;
    first.shutdown().await.map_err(|error| error.to_string())?;
    let reopened = runtime(&kv, &wire, claude)?;
    let (agent, _) = reopened
        .open_session(&session)
        .await
        .map_err(|error| error.to_string())?;
    ask(&agent, "Continue after reopening").await?;
    wire.verify()
}

pub(super) fn verify(seed: u64, mutation: WireParityMutation) -> Result<(), String> {
    if mutation == WireParityMutation::ClaudeRefusedPdfRecoverySkipped {
        claude_sim::mutate(claude_sim::Mutation::RefusedPdfRecoverySkipped);
    }
    if mutation == WireParityMutation::AntigravityRefusedPdfRecoverySkipped {
        nanocode_backend_antigravity::sim::mutate(
            nanocode_backend_antigravity::sim::Mutation::RefusedPdfRecoverySkipped,
        );
    }
    let claude = run_async(seed, "Claude refused PDF", |kv| check(kv, true));
    let antigravity = run_async(seed, "Antigravity refused PDF", |kv| check(kv, false));
    claude_sim::mutate(claude_sim::Mutation::None);
    nanocode_backend_antigravity::sim::mutate(nanocode_backend_antigravity::sim::Mutation::None);
    if claude.is_err() || antigravity.is_err() {
        return Err(format!(
            "refused PDF: Claude {claude:?}; Antigravity {antigravity:?}"
        ));
    }
    Ok(())
}
