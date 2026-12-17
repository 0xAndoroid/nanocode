use crate::{
    BodyFacts, Client, ClientError, ContentsBody, Endpoint, PlanAuth, PlanClient, PlanCredentials,
    RetryPolicy, StreamEvent, SubscriptionAuth, SubscriptionCredentials, wire::Reply,
};
use nanocode_http::StatusCode;
use nanocode_http::layer::{BoxFuture, Error, Request, Response, Sender};
use nanocode_sync::{FutureExt as _, Signal, Slot, oneshot, stream};
use nanocode_sys::base64::URL_SAFE_NO_PAD;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use std::{pin::pin, sync::Arc};

struct TokenEndpoint {
    requested: Signal,
    answer: Slot<oneshot::Receiver<()>>,
}

impl Sender for TokenEndpoint {
    fn send(&self, _: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            let answer = self.answer.take().expect("only one refresh");
            self.requested.fire();
            answer.await.unwrap();
            let body = br#"{"access_token":"renewed","expires_in":3600}"#.to_vec();
            Ok(Response::new(
                StatusCode::OK,
                Default::default(),
                Box::pin(stream::iter([Ok(body)])),
            ))
        })
    }
}

fn token_endpoint() -> (Arc<TokenEndpoint>, oneshot::Sender<()>) {
    let (reply, answer) = oneshot::channel();
    let endpoint = TokenEndpoint {
        requested: Signal::new(),
        answer: Slot::new(Some(answer)),
    };
    (Arc::new(endpoint), reply)
}

fn a_cancelled_caller_leaves_its_refresh_to_the_next<F>(
    token: impl Fn() -> F,
    endpoint: &TokenEndpoint,
    reply: oneshot::Sender<()>,
) where
    F: Future<Output = Result<String, String>>,
{
    nanocode_sync::block_on(async {
        nanocode_sync::select! {
            _ = token() => panic!("the token endpoint has not answered yet"),
            () = endpoint.requested.wait() => (),
        }
        let mut next = pin!(token());
        assert!(next.as_mut().now_or_never().is_none());
        reply
            .send(())
            .expect("the refresh must outlive its cancelled caller");
        assert_eq!(next.await.unwrap(), "renewed");
    });
}

#[test]
fn a_subscription_refresh_outlives_its_cancelled_caller() {
    let (endpoint, reply) = token_endpoint();
    let expired = SubscriptionCredentials {
        access_token: "expired".into(),
        refresh_token: "refresh".into(),
        expires_at: 1,
        project: "project".into(),
    };
    let auth = SubscriptionAuth::new(expired, endpoint.clone());
    a_cancelled_caller_leaves_its_refresh_to_the_next(|| auth.token(), &endpoint, reply);
}

#[test]
fn a_plan_refresh_outlives_its_cancelled_caller() {
    let (endpoint, reply) = token_endpoint();
    let expired = PlanCredentials {
        client: PlanClient {
            client_id: "client".into(),
            client_secret: "secret".into(),
        },
        access_token: "expired".into(),
        refresh_token: "refresh".into(),
        expires_at: 1,
        dpop_key: URL_SAFE_NO_PAD.encode([1; 32]),
        dpop_nonce: None,
    };
    let auth = PlanAuth::new(expired, endpoint.clone());
    a_cancelled_caller_leaves_its_refresh_to_the_next(|| auth.token(), &endpoint, reply);
}

const CUT: &str = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"partial\"},{\"functionCall\":{\"name\":\"run_command\",\"args\":{}}}]}}]}\n\n";
const COMPLETE: &str = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"done\"}]},\"finishReason\":\"STOP\"}]}\n\n";

struct CutStreams {
    cuts: usize,
    sends: AtomicUsize,
}

impl Sender for CutStreams {
    fn send(&self, _: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            let sent = self.sends.fetch_add(1, Ordering::Relaxed);
            let body = if sent < self.cuts { CUT } else { COMPLETE };
            Ok(Response::new(
                StatusCode::OK,
                Default::default(),
                Box::pin(stream::iter([Ok(body.as_bytes().to_vec())])),
            ))
        })
    }
}

fn stream_after_cuts(
    cuts: usize,
    max_retries: u32,
) -> (Result<Reply, ClientError>, Vec<String>, usize) {
    let sender = Arc::new(CutStreams {
        cuts,
        sends: AtomicUsize::new(0),
    });
    let endpoint = Endpoint::from_env(|name| (name == "GEMINI_API_KEY").then(|| "key".to_owned()))
        .expect("a Gemini API endpoint");
    let client = Client::new(endpoint, sender.clone()).with_retry(RetryPolicy {
        max_retries,
        initial: Duration::ZERO,
        multiplier: 1,
        service_disabled: &[],
    });
    let body = ContentsBody::new(Arc::new(Vec::new()), None, "]}".to_owned());
    let mut events = Vec::new();
    let outcome = nanocode_sync::block_on(client.stream_contents_events(
        "gemini-3-pro-high",
        body,
        &BodyFacts::default(),
        &mut |event| match event {
            StreamEvent::Part(part) => events.push(match &part.function_call {
                Some(call) => format!("call {}", call.name),
                None => format!("text {}", part.text.as_deref().unwrap_or_default()),
            }),
            StreamEvent::Retrying { error_class, .. } => {
                events.push(format!("retry {error_class}"))
            }
            _ => {}
        },
    ));
    let sends = sender.sends.load(Ordering::Relaxed);
    (outcome.map(|(reply, _)| reply), events, sends)
}

#[test]
fn a_stream_cut_before_finish_reason_is_retried_without_its_parts() {
    let (reply, events, sends) = stream_after_cuts(1, 4);
    let reply = reply.expect("the retried stream completes");
    assert_eq!(sends, 2);
    assert_eq!(
        events,
        [
            "text partial",
            "call run_command",
            "retry incomplete_stream",
            "text done"
        ]
    );
    assert_eq!(reply.finish_reason.as_deref(), Some("STOP"));
    assert_eq!(reply.parts.len(), 1);
    assert_eq!(reply.parts[0].text.as_deref(), Some("done"));
    assert!(reply.parts[0].function_call.is_none());
}

#[test]
fn a_stream_cut_on_every_attempt_fails_with_the_attempt_count() {
    let (reply, events, sends) = stream_after_cuts(usize::MAX, 2);
    assert_eq!(sends, 3);
    assert_eq!(
        events
            .iter()
            .filter(|event| event.starts_with("retry"))
            .count(),
        2
    );
    let error = reply.expect_err("every attempt was cut").to_string();
    assert_eq!(
        error,
        "Gemini response could not be decoded: stream ended before finishReason after 3 attempts"
    );
}
