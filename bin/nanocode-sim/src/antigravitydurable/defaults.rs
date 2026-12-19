use super::*;
use nanocode_backend_antigravity_client::{SubscriptionAuth, SubscriptionCredentials};

const SEARCH_MODEL: &str = "gemini-sim-search";
const PROJECT: &str = "sim-search-project";
const SEARCHES: u64 = 2;

#[derive(Default)]
struct DefaultWire {
    calls: AtomicU64,
    grounded: AtomicU64,
    catalogs: AtomicU64,
    subscription: bool,
    wrong: Atom<Vec<String>>,
}

struct DefaultSender(Arc<DefaultWire>);

impl DefaultSender {
    fn reply(
        &self,
        request: nanocode_http::layer::Request,
    ) -> Result<nanocode_http::layer::Response, String> {
        let wire = &self.0;
        let body: Value =
            serde_json::from_slice(request.body.as_bytes().ok_or("a streamed request body")?)
                .map_err(|error| error.to_string())?;
        if request.url.ends_with(":fetchAvailableModels") {
            wire.catalogs.fetch_add(1, Ordering::AcqRel);
            if body["project"] != PROJECT {
                return Err(format!("search catalog used the wrong project: {body}"));
            }
            return Ok(chunk_response(
                json!({"webSearchModelIds": [SEARCH_MODEL, "gemini-sim-alternate"]}),
                false,
            ));
        }
        if request.url.ends_with(":generateContent") {
            return Ok(self.search_reply(&request.url, &body));
        }
        let body = if wire.subscription {
            if body["requestType"] != "agent" {
                return Err(format!(
                    "subscription agent used request type {}",
                    body["requestType"]
                ));
            }
            &body["request"]
        } else {
            &body
        };
        let parts = match wire.calls.fetch_add(1, Ordering::AcqRel) {
            0 => {
                if declared(body) != ["exec", "wait"] {
                    return Err(format!(
                        "a session given no tools declared {:?}, not exec and wait",
                        declared(body)
                    ));
                }
                let description = declarations(body)
                    .find(|declaration| declaration["name"].as_str() == Some("exec"))
                    .and_then(|declaration| declaration["description"].as_str())
                    .unwrap_or_default();
                let missing = nanocode_backend_antigravity_tools::NAMES
                    .iter()
                    .filter(|name| !description.contains(&format!("### `{name}`")))
                    .collect::<Vec<_>>();
                if !missing.is_empty() {
                    return Err(format!(
                        "antigravity_default_tools_missing: a session given no tools lacks {missing:?}"
                    ));
                }
                vec![json!({"functionCall": {"name": "exec", "args": {
                    "code": concat!(
                        "await tools.search_web({query: 'Find a simulated result'});",
                        "await tools.search_web({query: 'Find another result'});",
                    )
                }}})]
            }
            _ => vec![json!({"text": DONE})],
        };
        Ok(model_response_for(parts, true, wire.subscription))
    }

    fn search_reply(&self, url: &str, body: &Value) -> nanocode_http::layer::Response {
        let wire = &self.0;
        if let Err(error) = check_origin(SESSION, Some(TURN)) {
            wire.wrong.update(|wrong| wrong.push(error.clone()));
        }
        wire.grounded.fetch_add(1, Ordering::AcqRel);
        let chunk = json!({"candidates": [{"content": {
            "role": "model", "parts": [{"text": "Grounding answer"}]
        }, "finishReason": "STOP"}]});
        let reply = if wire.subscription {
            if body["model"] != SEARCH_MODEL || body["requestType"] != "web_search" {
                wire.wrong.update(|wrong| {
                    wrong.push(format!(
                        "subscription search used model {} and request type {}",
                        body["model"], body["requestType"]
                    ));
                });
            }
            json!({"response": chunk})
        } else {
            if !url.ends_with(&format!("/models/{MODEL}:generateContent")) {
                wire.wrong.update(|wrong| {
                    wrong.push(format!("Gemini API search used URL {url}"));
                });
            }
            chunk
        };
        chunk_response(reply, false)
    }
}

impl nanocode_http::layer::Sender for DefaultSender {
    fn send(
        &self,
        request: nanocode_http::layer::Request,
    ) -> nanocode_http::layer::BoxFuture<
        '_,
        Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
    > {
        Box::pin(async move {
            self.reply(request)
                .map_err(nanocode_http::layer::Error::new)
        })
    }
}

async fn run(wire: Arc<DefaultWire>, media: &Media) -> Result<(), String> {
    let (store, _facts) = media.open(Store::Kv).await?;
    let sender = Arc::new(DefaultSender(Arc::clone(&wire)));
    let mut harness = harness(sender.clone(), false);
    if wire.subscription {
        let auth = SubscriptionAuth::new(
            SubscriptionCredentials {
                access_token: "sim-access".to_owned(),
                refresh_token: "sim-refresh".to_owned(),
                expires_at: u64::MAX,
                project: PROJECT.to_owned(),
            },
            sender,
        );
        harness = harness.endpoint(Endpoint {
            base_url: "http://model.sim".to_owned(),
            auth: Auth::Subscription(auth),
            user_agent: "sim".to_owned(),
            route: Route::Antigravity {
                project: PROJECT.to_owned(),
            },
            notice: None,
        });
    }
    let runtime = Nanocode::builder()
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir())
        .durability(store)
        .google(harness)
        .for_backend::<Gemini>()
        .model(MODEL)
        .build()
        .map_err(|error| format!("runtime build: {error}"))?;
    let (agent, events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| format!("open: {error}"))?;
    drop(events);
    let done = agent
        .prompt(PromptRequest::new(PROMPT).request_id(TURN))
        .await
        .map_err(|error| format!("admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("turn: {error}"))?;
    if done.final_message != DONE {
        return Err(format!(
            "the default-tools turn ended with {:?}",
            done.final_message
        ));
    }
    let grounded = wire.grounded.load(Ordering::Acquire);
    if grounded != SEARCHES {
        return Err(format!(
            "search_web made {grounded} grounding requests, expected {SEARCHES}"
        ));
    }
    let catalogs = wire.catalogs.load(Ordering::Acquire);
    let expected = u64::from(wire.subscription);
    if catalogs != expected {
        return Err(format!(
            "search_web fetched {catalogs} catalogs, expected {expected}"
        ));
    }
    Ok(())
}

pub(super) fn simulate(seed: u64, subscription: bool) -> (u64, Vec<String>) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let media = media(seed, &clock);
    let wire = Arc::new(DefaultWire {
        subscription,
        ..DefaultWire::default()
    });
    let mut wrong = Vec::new();
    match epoch(
        seed,
        &clock,
        "antigravity defaults",
        run(Arc::clone(&wire), &media),
    ) {
        (_, Some(Ok(()))) => {}
        (_, Some(Err(error))) => wrong.push(error),
        (ended, None) => wrong.push(format!(
            "antigravity defaults ended {ended:?} without a result"
        )),
    }
    wrong.extend(wire.wrong.get().iter().cloned());
    (wire.calls.load(Ordering::Acquire), wrong)
}
