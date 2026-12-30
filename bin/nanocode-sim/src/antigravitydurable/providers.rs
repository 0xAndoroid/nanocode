use super::*;
use nanocode::pi::{OpenAiEndpoint, Pi, PiBuilder, PiHarness};
use nanocode_http::{
    StatusCode,
    header::HeaderMap,
    layer::{BoxFuture, Error, Request, Response, Sender},
};
use nanocode_tool_host::{
    SessionEnvironment, Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult,
    contract::ToolCallFuture, runtime::DynamicToolProvider,
};

const TOOL: &str = "mcp__sim__echo";
const RESULT: &str = "simulated MCP echo result";

#[derive(Default)]
struct Registration {
    starts: AtomicU64,
    bound: AtomicBool,
    searched: AtomicBool,
}

struct Provider(Arc<Registration>);

impl DynamicToolProvider for Provider {
    fn bind_session(&self, session: &SessionEnvironment) {
        self.0
            .bound
            .store(session.session_id() == SESSION, Ordering::Release);
    }

    fn start(&self) {
        self.0.starts.fetch_add(1, Ordering::AcqRel);
    }

    fn direct_tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(Search(Arc::clone(&self.0)))]
    }
    fn available_definitions(&self) -> Vec<ToolDefinition> {
        if !self.0.searched.load(Ordering::Acquire) {
            return Vec::new();
        }
        vec![ToolDefinition::function(
            TOOL,
            "Run the simulated MCP echo tool",
            json!({"type": "object", "properties": {}}),
        )]
    }

    fn execute<'a, 'b, 'c, 'call>(
        &'a self,
        name: &'b str,
        _: Value,
        _: ToolContext<'c>,
    ) -> BoxFuture<'call, Option<ToolOutput>>
    where
        'a: 'call,
        'b: 'call,
        'c: 'call,
        Self: 'call,
    {
        Box::pin(async move { (name == TOOL).then(|| ToolOutput::text(RESULT)) })
    }
}

struct Search(Arc<Registration>);

impl Tool for Search {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::tool_search(
            "client",
            "Find a simulated MCP tool",
            json!({"type": "object", "properties": {"query": {"type": "string"}}}),
        )
    }

    fn execute<'a, 'b, 'call>(
        &'a self,
        _: ToolInput,
        _: ToolContext<'b>,
    ) -> ToolCallFuture<'call, ToolResult>
    where
        'a: 'call,
        'b: 'call,
        Self: 'call,
    {
        Box::pin(async {
            self.0.searched.store(true, Ordering::Release);
            Ok(ToolOutput::text(TOOL))
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Case {
    AntigravityCode,
    AntigravityDirect,
    Pi,
}

enum Round {
    Discover,
    Invoke,
    Finish,
}

struct Model {
    case: Case,
    bodies: Arc<Atom<Vec<Value>>>,
}

impl Sender for Model {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            let bytes = request.body.collect().await?;
            let body: Value =
                serde_json::from_slice(&bytes).map_err(|error| Error::new(error.to_string()))?;
            let round = self.bodies.update(|bodies| {
                let round = match bodies.as_slice() {
                    [] => Round::Discover,
                    [_] => Round::Invoke,
                    _ => Round::Finish,
                };
                bodies.push(body.clone());
                round
            });
            let call = self.case.call(round);
            Ok(match self.case {
                Case::Pi => pi_response(call),
                _ => {
                    let part = match call {
                        Some((name, args)) => json!({"functionCall": {"name": name, "args": args}}),
                        None => json!({"text": DONE}),
                    };
                    model_response(vec![part], true)
                }
            })
        })
    }
}

impl Case {
    fn call(self, round: Round) -> Option<(&'static str, Value)> {
        match (self, round) {
            (Self::AntigravityCode, Round::Discover) => Some((
                "python",
                json!({
                    "description": "Find the echo tool", "code": "print(tools.tool_search(query='echo'))"
                }),
            )),
            (Self::AntigravityCode, Round::Invoke) => Some((
                "python",
                json!({
                    "description": "Invoke echo", "code": "print(tools.mcp__sim__echo())"
                }),
            )),
            (_, Round::Discover) => Some(("tool_search", json!({"query": "echo"}))),
            (_, Round::Invoke) => Some((TOOL, json!({}))),
            _ => None,
        }
    }
}

fn pi_response(call: Option<(&str, Value)>) -> Response {
    let item = match call {
        Some((name, args)) => json!({
            "type": "function_call", "name": name, "arguments": args.to_string(),
            "id": format!("fc_{name}"), "call_id": format!("call_{name}"),
        }),
        None => json!({"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": DONE}
        ]}),
    };
    let output = json!({"type": "response.output_item.done", "item": item});
    let done = json!({
        "type": "response.completed",
        "response": {"model": "gpt-6.2-astra", "status": "completed",
                     "usage": {"input_tokens": 1, "output_tokens": 1}}
    });
    let sse = format!("data: {output}\n\ndata: {done}\n\n");
    Response::new(
        StatusCode::OK,
        HeaderMap::new(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(sse.into_bytes()) },
        )),
    )
}

async fn run(case: Case, media: &Media) -> Result<(), String> {
    let (store, _) = media.open(Store::Kv).await?;
    let registration = Arc::new(Registration::default());
    let bodies = Arc::new(Atom::new(Vec::new()));
    let sender = Arc::new(Model {
        case,
        bodies: Arc::clone(&bodies),
    });
    let builder = Nanocode::builder(crate::context())
        .runner_management(false)
        .durability(store)
        .workspace(std::env::temp_dir())
        .tools(match case {
            Case::AntigravityCode => {
                agy_tools().code_mode_host(crate::simpython::SimPythonHost::code_only())
            }
            Case::AntigravityDirect | Case::Pi => agy_tools()
                .into_builder()
                .exposure(nanocode_tool_host::ToolExposure::DirectOnly)
                .build()
                .map_err(|e| e.to_string())?,
        })
        .tool_provider(Provider(Arc::clone(&registration)));
    let runtime = match case {
        Case::Pi => builder
            .pi(PiHarness::new().sender(sender).openai(OpenAiEndpoint {
                base_url: "http://model.sim".to_owned(),
                api_key: Some("sim".to_owned()),
                ..OpenAiEndpoint::default()
            }))
            .for_backend::<Pi>()
            .model("gpt-6.2-astra".to_owned())
            .build(),
        Case::AntigravityCode | Case::AntigravityDirect => builder
            .google(harness(sender, matches!(case, Case::AntigravityDirect)))
            .for_backend::<Gemini>()
            .model(MODEL)
            .build(),
    }
    .map_err(|error| error.to_string())?;
    let (agent, events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| error.to_string())?;
    drop(events);
    let turn = agent
        .prompt(PROMPT)
        .await
        .map_err(|error| error.to_string())?;
    turn.result().await.map_err(|error| error.to_string())?;
    verify(case, &registration, &bodies.get())
}

fn verify(case: Case, registration: &Registration, bodies: &[Value]) -> Result<(), String> {
    let starts = registration.starts.load(Ordering::Acquire);
    if starts != 1 || !registration.bound.load(Ordering::Acquire) {
        return Err(format!(
            "{case:?}: expected one provider start on the session, got {starts}"
        ));
    }
    let body = bodies.first().ok_or("no model request")?;
    let visible = match case {
        Case::Pi => body["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|tool| tool["name"] == "tool_search"),
        Case::AntigravityDirect => declared(body).contains(&"tool_search"),
        Case::AntigravityCode => declarations(body).any(|tool| {
            tool["name"] == "python"
                && tool["description"]
                    .as_str()
                    .is_some_and(|description| description.contains("tool_search"))
        }),
    };
    if !visible {
        return Err(format!(
            "{case:?}: tool search was missing from the model request"
        ));
    }
    if !bodies
        .last()
        .is_some_and(|body| body.to_string().contains(RESULT))
    {
        return Err(format!(
            "{case:?}: the model did not receive the provider tool result"
        ));
    }
    if !matches!(case, Case::Pi) && bodies.iter().any(|next| next["tools"] != body["tools"]) {
        return Err(format!(
            "{case:?}: provider discovery changed the tool prefix"
        ));
    }
    Ok(())
}

pub(super) fn simulate(seed: u64, skip_providers: bool) -> Vec<String> {
    use nanocode_backend_pi::sim::{Mutation, mutate};
    if skip_providers {
        mutate(Mutation::ConfiguredProvidersMissing);
    }
    let wrong = [Case::AntigravityCode, Case::AntigravityDirect, Case::Pi]
        .into_iter()
        .filter_map(|case| {
            let clock = Clock::new();
            crate::host::enter(seed, &clock);
            let media = media(seed, &clock);
            match epoch(seed, &clock, "configured providers", run(case, &media)) {
                (_, Some(result)) => result.err(),
                (ended, None) => Some(format!("{case:?}: provider epoch ended {ended:?}")),
            }
        })
        .collect();
    mutate(Mutation::None);
    wrong
}
