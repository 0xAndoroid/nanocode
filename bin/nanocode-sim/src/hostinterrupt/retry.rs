use std::{
    ops::RangeInclusive,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

use nanocode::{
    CodexHarness, Nanocode, OpenAi, Tools,
    codex::{
        Model,
        transport::{
            ResponsesTransport,
            host::{
                ConnectedHost, HostConnectRequest, HostError, HostFuture, HostHttpResponse,
                HostTransport, send_http,
            },
        },
    },
    http::{BoxFuture, Error, Request, Response, Sender},
};
use nanocode_backend_codex::client::transport::ResponsesError;
use nanocode_gatelog::{Codec, MemoryGates};
use nanocode_gates::{GateConfig, GateFacts, Policy, Window};
use nanocode_http::types::{HeaderValue, StatusCode, header::RETRY_AFTER};
use serde_json::json;

use super::{ANSWER, BASE_URL, NoEffects, Reply, codex_events};
use crate::{
    executor::{Clock, Ended},
    host,
    steercarry::{epoch, event_stream},
};

pub(super) fn verify(seed: u64) -> Result<(), String> {
    const RETRY_AFTER_SECS: u64 = 58;
    let error = json!({
        "type": "rate_limit_error",
        "code": "turn_rate_limit_exceeded",
        "message": "Codex is at capacity, please try again later"
    });
    let headers = json!({"Retry-After": RETRY_AFTER_SECS.to_string()});
    let events = [
        json!({"type": "error", "status": 429, "headers": headers, "error": error}),
        json!({
            "type": "response.failed", "headers": headers, "response": {"error": error}
        }),
    ];
    host::entered(seed, &Clock::new(), || {
        for event in events {
            let responses_error = ResponsesError::api_event(event.to_string());
            let advice = responses_error.retry_advice();
            let class = advice.as_ref().map(|advice| advice.class);
            if class != Some("api_rate_limit") {
                return Err(format!(
                    "Codex turn rate limit has class {class:?}: {event}"
                ));
            }
            let delay = advice.and_then(|advice| advice.server_delay);
            let remaining = delay.map(|delay| delay.remaining_delay());
            if remaining != Some(Duration::from_secs(RETRY_AFTER_SECS)) {
                return Err(format!(
                    "Codex turn rate limit has retry delay {remaining:?}: {event}"
                ));
            }
        }
        Ok(())
    })
}

#[derive(Clone)]
struct Wire {
    status: StatusCode,
    retry_after: Option<HeaderValue>,
    calls: Arc<AtomicU32>,
}

impl Sender for Wire {
    fn send(&self, _request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        let first = self.calls.fetch_add(1, Ordering::Relaxed) == 0;
        let mut headers = event_stream();
        let (status, body) = if first {
            if let Some(retry_after) = &self.retry_after {
                headers.insert(RETRY_AFTER, retry_after.clone());
            }
            (
                self.status,
                json!({"error": {"message": "Please try again"}}).to_string(),
            )
        } else {
            (StatusCode::OK, codex_events(1, &Reply::Text(ANSWER)))
        };
        Box::pin(async move {
            Ok(Response::new(
                status,
                headers,
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

impl HostTransport for Wire {
    fn connect<'a>(
        &'a self,
        _request: HostConnectRequest<'a>,
    ) -> HostFuture<'a, Result<ConnectedHost, HostError>> {
        Box::pin(async { Err(HostError::new("the simulated host serves HTTPS only")) })
    }

    fn http<'a>(
        &'a self,
        request: HostConnectRequest<'a>,
        body: &'a str,
    ) -> HostFuture<'a, Result<HostHttpResponse, HostError>> {
        Box::pin(send_http(self, request, body))
    }

    fn sleep<'a>(&'a self, _session_id: &'a str, duration: Duration) -> HostFuture<'a, ()> {
        Box::pin(nanocode_platform::sleep(duration))
    }
}

async fn answer(wire: Wire) -> Result<(), String> {
    let openai = OpenAi::builder("sk-sim")
        .api_base_url(BASE_URL)
        .transport(ResponsesTransport::Https)
        .model(Model::Luna)
        .host_transport(wire)
        .build()
        .map_err(|error| error.to_string())?;
    let gates = GateFacts::new(GateConfig {
        store: Arc::new(MemoryGates::new()),
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(1),
            thinking: nanocode_gatelog::ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
            false,
            Vec::new(),
        )),
        tools: Arc::new(NoEffects),
        workspace: None,
    });
    let runtime = Nanocode::builder(crate::context())
        .gates(Arc::new(gates))
        .openai(CodexHarness::new(openai))
        .runner_management(false)
        .tools(
            Tools::builder()
                .without_defaults()
                .build()
                .map_err(|error| error.to_string())?,
        )
        .workspace(std::env::temp_dir())
        .build()
        .map_err(|error| error.to_string())?;
    let (agent, _events) = runtime
        .spawn()
        .session_id(super::SESSION)
        .build()
        .await
        .map_err(|error| error.to_string())?;
    let turn = agent
        .prompt("Answer once")
        .await
        .map_err(|error| error.to_string())?;
    let result = turn.result().await.map_err(|error| error.to_string())?;
    if result.final_message != ANSWER {
        return Err(format!("Codex returned {:?}", result.final_message));
    }
    agent.shutdown().await.map_err(|error| error.to_string())?;
    runtime.shutdown().await.map_err(|error| error.to_string())
}

struct Case {
    status: StatusCode,
    retry_after: Option<&'static str>,
    expected_ms: RangeInclusive<u128>,
}

pub(super) fn verify_first_retry(seed: u64) -> Result<(), String> {
    let mut failures = Vec::new();
    for Case {
        status,
        retry_after,
        expected_ms,
    } in [
        Case {
            status: StatusCode::SERVICE_UNAVAILABLE,
            retry_after: None,
            expected_ms: 900..=1_100,
        },
        Case {
            status: StatusCode::TOO_MANY_REQUESTS,
            retry_after: Some("2"),
            expected_ms: 2_000..=2_000,
        },
        Case {
            status: StatusCode::TOO_MANY_REQUESTS,
            retry_after: Some("60"),
            expected_ms: 60_000..=60_000,
        },
    ] {
        let clock = Clock::new();
        let calls = Arc::new(AtomicU32::new(0));
        let wire = Wire {
            status,
            retry_after: retry_after.map(HeaderValue::from_static),
            calls: Arc::clone(&calls),
        };
        let (ended, result) = host::entered(seed, &clock, || {
            epoch(seed, &clock, "Codex first retry", answer(wire))
        });
        let elapsed_ms = Duration::from_nanos(clock.now_ns()).as_millis();
        let calls = calls.load(Ordering::Relaxed);
        if ended != Ended::Finished
            || result != Some(Ok(()))
            || calls != 2
            || !expected_ms.contains(&elapsed_ms)
        {
            failures.push(format!(
                "Codex {status}: {elapsed_ms} ms, expected {expected_ms:?} ms, \
                 {calls} requests, {ended:?} {result:?}"
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}
