use crate::{
    PlanAuth, PlanClient, PlanCredentials, PlanStore, SubscriptionAuth, SubscriptionCredentials,
    SubscriptionStore,
};
use nanocode_http::StatusCode;
use nanocode_http::layer::{BoxFuture, Error, Request, Response, Sender};
use nanocode_sync::{Atom, FutureExt as _, Signal, Slot, oneshot, stream};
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

struct Replies {
    left: Atom<Vec<(u16, &'static str, Option<SubscriptionCredentials>)>>,
    store: SubscriptionStore,
}

impl Sender for Replies {
    fn send(&self, _: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            let mut left = self.left.read(Clone::clone);
            let (status, body, signed_in) = left.remove(0);
            self.left.set(left);
            if let Some(login) = signed_in {
                self.store.save(&login).await.unwrap();
            }
            Ok(Response::new(
                StatusCode::from_u16(status).unwrap(),
                Default::default(),
                Box::pin(stream::iter([Ok(body.as_bytes().to_vec())])),
            ))
        })
    }
}

const RENEWED: &str = r#"{"access_token":"renewed","expires_in":3600}"#;

fn login(name: &str, expires_at: u64) -> SubscriptionCredentials {
    SubscriptionCredentials {
        access_token: name.into(),
        refresh_token: format!("{name}-refresh"),
        expires_at,
        project: "project".into(),
    }
}

fn idle_session<const N: usize>(
    replies: [(u16, &'static str, Option<SubscriptionCredentials>); N],
    check: impl AsyncFnOnce(SubscriptionAuth, Arc<Replies>),
) {
    let home = std::env::temp_dir().join(nanocode_platform::uuid_v4().to_string());
    let store = SubscriptionStore::new(home.join("login.json"));
    let endpoint = Arc::new(Replies {
        left: Atom::new(replies.into()),
        store: store.clone(),
    });
    nanocode_sync::block_on(async {
        store.save(&login("own", 1)).await.unwrap();
        let auth = store.load_auth(endpoint.clone()).await.unwrap();
        store.save(&login("sibling", 1)).await.unwrap();
        check(auth, endpoint).await;
    });
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
fn a_session_idle_past_two_logins_refreshes_the_stored_one() {
    idle_session([(200, RENEWED, None)], async |auth, endpoint| {
        assert_eq!(auth.token().await.unwrap(), "renewed");
        let stored = endpoint.store.load().await.unwrap();
        assert_eq!(stored.access_token, "renewed");
        assert_eq!(stored.refresh_token, "sibling-refresh");
    });
}

#[test]
fn a_refused_login_is_not_sent_again_and_a_new_one_is_used() {
    for error in ["invalid_grant", "unauthorized_client"] {
        let body = match error {
            "invalid_grant" => r#"{"error":"invalid_grant"}"#,
            _ => r#"{"error":"unauthorized_client"}"#,
        };
        idle_session(
            [(400, body, None), (200, RENEWED, None)],
            async |auth, endpoint| {
                for _ in 0..2 {
                    assert!(auth.token().await.unwrap_err().contains(error));
                }
                assert_eq!(endpoint.left.read(Vec::len), 1);
                endpoint.store.save(&login("signed-in", 1)).await.unwrap();
                assert_eq!(auth.token().await.unwrap(), "renewed");
            },
        );
    }
}

#[test]
fn a_server_error_fails_only_its_own_request() {
    idle_session(
        [(503, "{}", None), (200, RENEWED, None)],
        async |auth, endpoint| {
            assert!(auth.token().await.unwrap_err().contains("503"));
            assert_eq!(endpoint.left.read(Vec::len), 1);
            assert_eq!(auth.token().await.unwrap(), "renewed");
        },
    );
}

#[test]
fn a_sign_in_during_a_refresh_wins() {
    let signed_in = login("signed-in", 9_999_999_999);
    idle_session([(200, RENEWED, Some(signed_in))], async |auth, endpoint| {
        assert_eq!(auth.token().await.unwrap(), "signed-in");
        assert_eq!(auth.token().await.unwrap(), "signed-in");
        let stored = endpoint.store.load().await.unwrap();
        assert_eq!(stored.access_token, "signed-in");
    });
}

#[derive(Clone)]
enum ScriptedReply {
    Status(u16, &'static str),
    Transport,
    Interrupted,
}

struct PlanReplies {
    left: Atom<Vec<(ScriptedReply, Option<PlanCredentials>)>>,
    store: PlanStore,
}

impl Sender for PlanReplies {
    fn send(&self, _: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            let (reply, signed_in) = self.left.update(|left| left.remove(0));
            if let Some(login) = signed_in {
                self.store.save(&login).await.unwrap();
            }
            match reply {
                ScriptedReply::Status(status, body) => Ok(Response::new(
                    StatusCode::from_u16(status).unwrap(),
                    Default::default(),
                    Box::pin(stream::iter([Ok(body.as_bytes().to_vec())])),
                )),
                ScriptedReply::Transport => Err(Error::new("connection reset")),
                ScriptedReply::Interrupted => Ok(Response::new(
                    StatusCode::OK,
                    Default::default(),
                    Box::pin(stream::iter([Err(Error::new("stream cut"))])),
                )),
            }
        })
    }
}

fn plan_login(name: &str, expires_at: u64) -> PlanCredentials {
    PlanCredentials {
        client: PlanClient {
            client_id: "client".into(),
            client_secret: "secret".into(),
        },
        access_token: name.into(),
        refresh_token: format!("{name}-refresh"),
        expires_at,
        dpop_key: URL_SAFE_NO_PAD.encode([1; 32]),
        dpop_nonce: None,
    }
}

fn with_plan_session<const N: usize>(
    replies: [(ScriptedReply, Option<PlanCredentials>); N],
    check: impl AsyncFnOnce(PlanAuth, Arc<PlanReplies>),
) {
    let home = std::env::temp_dir().join(nanocode_platform::uuid_v4().to_string());
    let store = PlanStore::new(home.join("plan.json"));
    let endpoint = Arc::new(PlanReplies {
        left: Atom::new(replies.into()),
        store: store.clone(),
    });
    nanocode_sync::block_on(async {
        store.save(&plan_login("own", 1)).await.unwrap();
        let auth = store.load_auth(endpoint.clone()).await.unwrap();
        check(auth, endpoint).await;
    });
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
fn plan_transient_refresh_failures_do_not_latch_session() {
    for failure in [
        ScriptedReply::Status(503, "{}"),
        ScriptedReply::Transport,
        ScriptedReply::Interrupted,
    ] {
        with_plan_session(
            [(failure, None), (ScriptedReply::Status(200, RENEWED), None)],
            async |auth, endpoint| {
                assert!(auth.token().await.is_err());
                assert_eq!(endpoint.left.read(Vec::len), 1);
                assert_eq!(auth.token().await.unwrap(), "renewed");
                assert_eq!(endpoint.left.read(Vec::len), 0);
            },
        );
    }
}

#[test]
fn plan_refused_login_is_not_resent_and_renewed_file_recovers() {
    for error in ["invalid_grant", "unauthorized_client"] {
        let body = match error {
            "invalid_grant" => r#"{"error":"invalid_grant"}"#,
            _ => r#"{"error":"unauthorized_client"}"#,
        };
        with_plan_session(
            [
                (ScriptedReply::Status(400, body), None),
                (ScriptedReply::Status(200, RENEWED), None),
            ],
            async |auth, endpoint| {
                for _ in 0..2 {
                    assert!(auth.token().await.unwrap_err().contains(error));
                }
                assert_eq!(endpoint.left.read(Vec::len), 1);
                endpoint
                    .store
                    .save(&plan_login("signed-in", 1))
                    .await
                    .unwrap();
                assert_eq!(auth.token().await.unwrap(), "renewed");
            },
        );
    }
}

#[test]
fn plan_idle_past_expired_stored_login_refreshes_stored_login() {
    with_plan_session(
        [(ScriptedReply::Status(200, RENEWED), None)],
        async |auth, endpoint| {
            endpoint
                .store
                .save(&plan_login("sibling", 1))
                .await
                .unwrap();
            assert_eq!(auth.token().await.unwrap(), "renewed");
            let stored = endpoint.store.load().await.unwrap();
            assert_eq!(stored.access_token, "renewed");
            assert_eq!(stored.refresh_token, "sibling-refresh");
        },
    );
}

#[test]
fn plan_sign_in_during_refresh_wins() {
    let signed_in = plan_login("signed-in", 9_999_999_999);
    with_plan_session(
        [(ScriptedReply::Status(200, RENEWED), Some(signed_in))],
        async |auth, endpoint| {
            assert_eq!(auth.token().await.unwrap(), "signed-in");
            assert_eq!(auth.token().await.unwrap(), "signed-in");
            let stored = endpoint.store.load().await.unwrap();
            assert_eq!(stored.access_token, "signed-in");
        },
    );
}
