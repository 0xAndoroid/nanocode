use super::{
    ClaudeSubscription, ClaudeSubscriptionCommit, ClaudeSubscriptionConfig, ClaudeSubscriptionHost,
    ClaudeSubscriptionHostError, ClaudeSubscriptionHttpRequest, ClaudeSubscriptionHttpResponse,
    ClaudeSubscriptionStatus, ClaudeSubscriptionStoreValue, Identity, State, Token,
    is_authenticated_payload,
};
use crate::{ClaudeAuthFuture, ClaudeAuthProvider};
use nanocode_executor::Builder;
use nanocode_http::types::header::AUTHORIZATION;
use nanocode_sync::{Atom, FutureExt as _, Signal, Slot, oneshot};
use std::{pin::pin, sync::Arc};

#[derive(Default)]
struct RenewalHost {
    stored: Atom<ClaudeSubscriptionStoreValue>,
    next_load: Slot<oneshot::Receiver<ClaudeSubscriptionStoreValue>>,
    requested: Signal,
    persisted: Signal,
    response: Slot<oneshot::Receiver<()>>,
}

impl ClaudeSubscriptionHost for RenewalHost {
    fn load<'a>(
        &'a self,
        _: &'a str,
    ) -> ClaudeAuthFuture<'a, Result<ClaudeSubscriptionStoreValue, ClaudeSubscriptionHostError>>
    {
        Box::pin(async {
            Ok(match self.next_load.take() {
                Some(load) => load.await.unwrap(),
                None => self.stored.read(Clone::clone),
            })
        })
    }

    fn compare_and_swap<'a>(
        &'a self,
        _: &'a str,
        revision: u64,
        payload: &'a str,
    ) -> ClaudeAuthFuture<'a, Result<ClaudeSubscriptionCommit, ClaudeSubscriptionHostError>> {
        Box::pin(async move {
            let result = self.stored.update(|stored| {
                if stored.revision != revision {
                    return ClaudeSubscriptionCommit::Conflict(stored.revision);
                }
                stored.revision += 1;
                stored.payload = Some(payload.to_owned());
                ClaudeSubscriptionCommit::Committed(stored.revision)
            });
            if matches!(result, ClaudeSubscriptionCommit::Committed(_))
                && self.requested.is_fired()
                && is_authenticated_payload(payload)
            {
                self.persisted.fire();
            }
            Ok(result)
        })
    }

    fn request(
        &self,
        request: ClaudeSubscriptionHttpRequest,
    ) -> ClaudeAuthFuture<'_, Result<ClaudeSubscriptionHttpResponse, ClaudeSubscriptionHostError>>
    {
        Box::pin(async move {
            let body = match request.method() {
                "POST" => {
                    let reply = self.response.take().expect("only one renewal");
                    self.requested.fire();
                    reply.await.unwrap();
                    serde_json::json!({
                        "access_token": "renewed", "refresh_token": "rotated",
                        "expires_in": 3600, "scope": "user:profile user:inference"
                    })
                }
                "GET" => serde_json::json!({
                    "account": {"uuid": "account"}, "organization": {"uuid": "org"}
                }),
                _ => unreachable!(),
            };
            Ok(ClaudeSubscriptionHttpResponse {
                status: 200,
                body: body.to_string(),
            })
        })
    }
}

async fn expired_subscription() -> (ClaudeSubscription, Arc<RenewalHost>, oneshot::Sender<()>) {
    let (reply, response) = oneshot::channel();
    let host = Arc::new(RenewalHost {
        response: Slot::new(Some(response)),
        ..RenewalHost::default()
    });
    let subscription =
        ClaudeSubscription::new(host.clone(), "test", ClaudeSubscriptionConfig::default()).unwrap();
    let expired = State::Ready {
        token: Token {
            access: "expired".into(),
            refresh: "original".into(),
            expires_at: 0,
            scopes: vec![],
            refresh_expires_at: None,
            expected_account: None,
            expected_organization: None,
        },
        identity: Identity {
            account: "account".into(),
            organization: "org".into(),
        },
    };
    subscription.save(0, expired).await.unwrap();
    (subscription, host, reply)
}

async fn cancel_during_renewal() -> (ClaudeSubscription, Arc<RenewalHost>, oneshot::Sender<()>) {
    let (subscription, host, reply) = expired_subscription().await;
    nanocode_sync::select! {
        _ = subscription.headers() => panic!("renewal has not returned yet"),
        () = host.requested.wait() => (),
    }
    assert_eq!(
        subscription.status().await.unwrap(),
        ClaudeSubscriptionStatus::ExchangeUncertain
    );
    (subscription, host, reply)
}

#[test]
fn readiness_loads_that_cross_a_renewal_use_the_renewed_token() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let (subscription, host, reply) = expired_subscription().await;
            let hold_load = || {
                let (release, load) = oneshot::channel();
                assert!(host.next_load.put(load).is_none());
                let mut headers = Box::pin(subscription.ready_headers());
                assert!(headers.as_mut().now_or_never().is_none());
                (release, headers)
            };
            let (release, mut early) = hold_load();
            let (delayed, stale) = hold_load();
            nanocode_sync::select! {
                _ = subscription.ready_headers() => panic!("renewal has not returned yet"),
                () = host.requested.wait() => (),
            }
            assert_eq!(
                subscription.status().await.unwrap(),
                ClaudeSubscriptionStatus::ExchangeUncertain
            );
            let claim = host.stored.read(Clone::clone);
            let mut late = pin!(subscription.ready_headers());
            assert!(late.as_mut().now_or_never().is_none());
            release.send(claim.clone()).unwrap();
            assert_eq!(early.as_mut().now_or_never(), None);

            reply.send(()).expect("renewal must survive cancellation");
            let headers = late.await.unwrap().unwrap();
            assert_eq!(headers[AUTHORIZATION], "Bearer renewed");
            assert_eq!(early.await.unwrap().unwrap(), headers);
            delayed.send(claim).unwrap();
            assert_eq!(stale.await.unwrap().unwrap(), headers);
        });
}

#[test]
fn readiness_skips_an_unowned_exchange_without_waiting() {
    nanocode_sync::block_on(async {
        let host = Arc::new(RenewalHost::default());
        let subscription =
            ClaudeSubscription::new(host.clone(), "test", ClaudeSubscriptionConfig::default())
                .unwrap();
        subscription.save(0, State::Exchanging).await.unwrap();
        assert!(matches!(
            subscription.ready_headers().now_or_never(),
            Some(None)
        ));
        assert!(!host.requested.is_fired());
    });
}

#[test]
fn cancelling_headers_during_renewal_keeps_the_account_usable() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let (subscription, _, reply) = cancel_during_renewal().await;
            assert!(subscription.headers().now_or_never().is_none());
            reply.send(()).expect("renewal must survive cancellation");
            let headers = subscription.ready_headers().await.unwrap().unwrap();
            assert_eq!(headers[AUTHORIZATION], "Bearer renewed");
        });
}

#[test]
fn renewal_persists_without_another_request_or_an_ambient_runtime() {
    nanocode_sync::block_on(async {
        let (subscription, host, reply) = cancel_during_renewal().await;
        drop(subscription);
        reply.send(()).expect("renewal must survive cancellation");
        host.persisted.wait().await;
        let reopened =
            ClaudeSubscription::new(host, "test", ClaudeSubscriptionConfig::default()).unwrap();
        let (_, State::Ready { token, .. }) = reopened.load().await.unwrap() else {
            panic!("renewal did not persist")
        };
        assert_eq!(token.refresh, "rotated");
        assert_eq!(
            reopened.headers().await.unwrap()[AUTHORIZATION],
            "Bearer renewed"
        );
    });
}
