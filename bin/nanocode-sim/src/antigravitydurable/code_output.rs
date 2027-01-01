use super::notices::exec;
use super::*;
use nanocode_backend_antigravity_tools::TRUNCATE_LIMIT;

const SHORT: &str = "short script output";
const HEAD: &str = "head of script output";
const TAIL: &str = "tail of script output";
const CUT: &str = "tokens truncated";
const REPEATS: u32 = 20_000;
const LARGE_BUDGET: u32 = 25_000;

#[derive(Default)]
struct Wire {
    calls: AtomicU64,
    wrong: Atom<Vec<String>>,
}

impl Wire {
    fn preview(&self, name: &str, body: &str) {
        if body.len() <= TRUNCATE_LIMIT
            || !body.contains(HEAD)
            || !body.contains(TAIL)
            || !body.contains(CUT)
        {
            self.wrong.update(|wrong| {
                wrong.push(format!(
                    "antigravity_code_output_unbounded: {name} returned {} bytes \
                     without a token-budgeted head and tail preview",
                    body.len(),
                ));
            });
        }
    }

    fn full(&self, expected_tool: &str, name: &str, body: &str) {
        let payload = format!("{HEAD}{}{TAIL}", "λ".repeat(REPEATS as usize));
        if name != expected_tool || !body.contains(&payload) || body.contains(CUT) {
            self.wrong.update(|wrong| {
                wrong.push(format!(
                    "antigravity_code_output_capped: {expected_tool} returned {} bytes \
                     for a {LARGE_BUDGET}-token budget and a {}-byte payload",
                    body.len(),
                    payload.len(),
                ));
            });
        }
    }
}

fn wait(body: &str, max_tokens: Option<u32>) -> Vec<Value> {
    let cell = body
        .split_once("Script running with cell ID ")
        .and_then(|(_, rest)| rest.split(|ch: char| !ch.is_ascii_digit()).next());
    vec![json!({"functionCall": {"name": "wait", "args": {
        "cell_id": cell, "yield_time_ms": 10000, "max_tokens": max_tokens,
    }}})]
}

struct Sender(Arc<Wire>);

impl nanocode_http::layer::Sender for Sender {
    fn send(
        &self,
        request: nanocode_http::layer::Request,
    ) -> nanocode_http::layer::BoxFuture<
        '_,
        Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
    > {
        Box::pin(async move {
            let request: Value =
                serde_json::from_slice(&request.body.collect().await?).unwrap_or(Value::Null);
            let response = request["contents"]
                .as_array()
                .and_then(|contents| contents.last())
                .and_then(|content| content["parts"].as_array())
                .and_then(|parts| parts.first())
                .map_or(&Value::Null, |part| &part["functionResponse"]);
            let name = response["name"].as_str().unwrap_or_default();
            let body = response["response"]["output"].as_str().unwrap_or_default();
            let flood = format!("text('{HEAD}' + 'λ'.repeat({REPEATS}) + '{TAIL}');");
            let yielded = || {
                exec(&format!(
                    "yield_control(); await new Promise(done => setTimeout(done, 300)); {flood}"
                ))
            };
            let parts = match self.0.calls.fetch_add(1, Ordering::AcqRel) {
                0 => exec(&format!("text('{SHORT}');")),
                1 => {
                    if !body.contains(SHORT) || body.contains(CUT) {
                        self.0.wrong.update(|wrong| {
                            wrong.push("short exec output changed".to_owned());
                        });
                    }
                    exec(&flood)
                }
                2 => {
                    self.0.preview(name, body);
                    vec![json!({"functionCall": {"name": "exec", "args": {
                        "code": flood, "max_output_tokens": LARGE_BUDGET,
                    }}})]
                }
                3 => {
                    self.0.full("exec", name, body);
                    yielded()
                }
                4 => wait(body, None),
                5 => {
                    self.0.preview(name, body);
                    yielded()
                }
                6 => wait(body, Some(LARGE_BUDGET)),
                _ => {
                    self.0.full("wait", name, body);
                    vec![json!({"text": DONE})]
                }
            };
            Ok(model_response(parts, true))
        })
    }
}

async fn run(wire: Arc<Wire>, media: &Media) -> Result<(), String> {
    let (store, facts) = media.open(Store::Kv).await?;
    let tools = Tools::builder()
        .without_defaults()
        .build()
        .map_err(|error| error.to_string())?;
    let runtime = runtime(Arc::new(Sender(wire)), store, facts, tools, false)?;
    let (agent, events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| error.to_string())?;
    drop(events);
    let turn = agent
        .prompt(PromptRequest::new(PROMPT).request_id("antigravity-code-output"))
        .await
        .map_err(|error| error.to_string())?;
    turn.result().await.map_err(|error| error.to_string())?;
    agent.shutdown().await.map_err(|error| error.to_string())
}

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let media = media(seed, &clock);
    let wire = Arc::new(Wire::default());
    let (ended, result) = epoch(
        seed,
        &clock,
        "antigravity code output",
        run(Arc::clone(&wire), &media),
    );
    let calls = wire.calls.load(Ordering::Acquire);
    let mut wrong = wire.wrong.read(Clone::clone);
    match (ended, result) {
        (Ended::Finished, Some(Ok(()))) if calls == 8 => {}
        (ended, result) => wrong.push(format!(
            "antigravity code output ended {ended:?} after {calls} model calls: {result:?}"
        )),
    }
    (calls, wrong)
}
