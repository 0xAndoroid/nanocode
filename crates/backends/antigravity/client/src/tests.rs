use crate::{PlanAuth, PlanClient, PlanCredentials, SubscriptionAuth, SubscriptionCredentials};
use nanocode_http::StatusCode;
use nanocode_http::layer::{BoxFuture, Error, Request, Response, Sender};
use nanocode_sync::{FutureExt as _, Signal, Slot, oneshot, stream};
use nanocode_sys::base64::URL_SAFE_NO_PAD;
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
