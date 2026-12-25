use super::{
    ClaudeIdentity, ClaudeSubscription, ClaudeSubscriptionCommit, ClaudeSubscriptionConfig,
    ClaudeSubscriptionError, ClaudeSubscriptionHost, ClaudeSubscriptionHostError,
    ClaudeSubscriptionHttpRequest, ClaudeSubscriptionHttpResponse, ClaudeSubscriptionLock,
    ClaudeSubscriptionStatus, ClaudeSubscriptionStoreValue, ResolveError, Restore, State, Token,
    TokenResolution, is_authenticated_payload, now,
};
use crate::{
    ClaudeAuthFuture, ClaudeAuthProvider,
    home::{HomeHost, HomeOnly, claude_home_identity},
};
use nanocode_executor::Builder;
use nanocode_http::types::header::AUTHORIZATION;
use nanocode_sync::{Atom, FutureExt as _, Signal, Slot, oneshot};
use std::{path::PathBuf, pin::pin, sync::Arc};

#[derive(Default)]
struct RenewalHost {
    stored: Atom<ClaudeSubscriptionStoreValue>,
    next_load: Slot<oneshot::Receiver<ClaudeSubscriptionStoreValue>>,
    requested: Signal,
    persisted: Signal,
    response: Slot<oneshot::Receiver<()>>,
    exchange_home: Option<PathBuf>,
    expires_in: Option<u64>,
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
                        "expires_in": self.expires_in.unwrap_or(3600),
                        "scope": "user:profile user:inference"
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

    fn exchange_lock<'a>(
        &'a self,
        key: &'a str,
    ) -> ClaudeAuthFuture<'a, Result<Option<ClaudeSubscriptionLock>, ClaudeSubscriptionHostError>>
    {
        let Some(home) = &self.exchange_home else {
            return Box::pin(async { Ok(None) });
        };
        let path = home.join(key);
        Box::pin(async move {
            nanocode_platform::spawn_blocking(move || {
                nanocode_home::claim::lock_file(&path, ".exchange.lock")
            })
            .await
            .map_err(|_| ClaudeSubscriptionHostError)?
            .map(|held| Some(ClaudeSubscriptionLock::new(held)))
            .map_err(|_| ClaudeSubscriptionHostError)
        })
    }
}

fn token(access: &str, expires_at: u64) -> Token {
    Token {
        access: access.into(),
        refresh: "original".into(),
        expires_at,
        scopes: vec![],
        refresh_expires_at: None,
        expected_account: None,
        expected_organization: None,
    }
}

fn identity() -> ClaudeIdentity {
    ClaudeIdentity {
        account: "account".into(),
        organization: "org".into(),
    }
}

fn scratch_home() -> PathBuf {
    let home = std::env::temp_dir().join(format!("nc-claude-{}", nanocode_platform::uuid_v4()));
    std::fs::create_dir_all(&home).unwrap();
    home
}

async fn expired_subscription(
    exchange_home: Option<PathBuf>,
) -> (ClaudeSubscription, Arc<RenewalHost>, oneshot::Sender<()>) {
    let (reply, response) = oneshot::channel();
    let host = Arc::new(RenewalHost {
        response: Slot::new(Some(response)),
        exchange_home,
        ..RenewalHost::default()
    });
    let subscription =
        ClaudeSubscription::new(host.clone(), "test", ClaudeSubscriptionConfig::default()).unwrap();
    let expired = State::Ready {
        token: token("expired", 0),
        identity: identity(),
    };
    subscription.save(0, expired).await.unwrap();
    (subscription, host, reply)
}

async fn cancel_during_renewal() -> (ClaudeSubscription, Arc<RenewalHost>, oneshot::Sender<()>) {
    let (subscription, host, reply) = expired_subscription(None).await;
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
            let (subscription, host, reply) = expired_subscription(None).await;
            let access = || async {
                let (access, _) = subscription
                    .resolve_token(&mut TokenResolution::Client, None)
                    .await
                    .unwrap();
                access
            };
            let hold_load = || {
                let (release, load) = oneshot::channel();
                assert!(host.next_load.put(load).is_none());
                let mut access = Box::pin(access());
                assert!(access.as_mut().now_or_never().is_none());
                (release, access)
            };
            let (release, mut early) = hold_load();
            let (delayed, stale) = hold_load();
            nanocode_sync::select! {
                _ = access() => panic!("renewal has not returned yet"),
                () = host.requested.wait() => (),
            }
            assert_eq!(
                subscription.status().await.unwrap(),
                ClaudeSubscriptionStatus::ExchangeUncertain
            );
            let claim = host.stored.read(Clone::clone);
            let mut late = pin!(access());
            assert!(late.as_mut().now_or_never().is_none());
            release.send(claim.clone()).unwrap();
            assert_eq!(early.as_mut().now_or_never(), None);

            reply.send(()).expect("renewal must survive cancellation");
            let renewed = late.await;
            assert_eq!(renewed, "renewed");
            assert_eq!(early.await, renewed);
            delayed.send(claim).unwrap();
            assert_eq!(stale.await, renewed);
        });
}

#[test]
fn a_second_subscription_waits_for_another_holders_renewal() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let home = scratch_home();
            let (refresher, host, reply) = expired_subscription(Some(home.clone())).await;
            let other =
                ClaudeSubscription::new(host.clone(), "test", ClaudeSubscriptionConfig::default())
                    .unwrap();
            let mut renewing = Box::pin(refresher.headers());
            nanocode_sync::select! {
                _ = renewing.as_mut() => panic!("renewal has not returned yet"),
                () = host.requested.wait() => (),
            }
            let mut waiting = Box::pin(other.headers());
            assert!(waiting.as_mut().now_or_never().is_none());
            reply.send(()).unwrap();
            let renewed = renewing.await.unwrap();
            assert_eq!(renewed[AUTHORIZATION], "Bearer renewed");
            assert_eq!(waiting.await.unwrap(), renewed);
            std::fs::remove_dir_all(&home).unwrap();
        });
}

#[test]
fn an_unguarded_store_never_takes_over_an_unowned_exchange() {
    nanocode_sync::block_on(async {
        let host = Arc::new(RenewalHost::default());
        let subscription =
            ClaudeSubscription::new(host.clone(), "test", ClaudeSubscriptionConfig::default())
                .unwrap();
        let restore = Restore {
            token: token("old", now() + 3_600_000),
            identity: identity(),
        };
        let claim = subscription
            .save(
                0,
                State::Exchanging {
                    restore: Some(restore),
                },
            )
            .await
            .unwrap();
        let error = subscription.headers().now_or_never().unwrap().unwrap_err();
        assert_eq!(
            error.reason(),
            ClaudeSubscriptionError::ExchangeUncertain.to_string()
        );
        assert_eq!(host.stored.read(|stored| stored.revision), claim);
        assert!(!host.requested.is_fired());
    });
}

#[test]
fn a_refresh_claim_its_holder_abandoned_restores_the_login() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let home = scratch_home();
            let stored = HomeHost::at(&home)
                .subscription("claude/acct".into())
                .unwrap();
            let login = || State::Ready {
                token: token("old", now() + 3_600_000),
                identity: identity(),
            };
            let ready = stored.save(0, login()).await.unwrap();
            let session = HomeOnly::at(&home, Some("acct")).unwrap();
            let holder = stored
                .inner
                .host
                .exchange_lock(&stored.inner.key)
                .await
                .unwrap();
            let State::Ready { token, identity } = login() else {
                unreachable!()
            };
            let restore = Some(Restore { token, identity });
            let claim = stored
                .save(ready, State::Exchanging { restore })
                .await
                .unwrap();
            drop(holder);
            assert_eq!(
                session.headers().await.unwrap()[AUTHORIZATION],
                "Bearer old"
            );
            let (revision, State::Ready { token, .. }) = stored.load().await.unwrap() else {
                panic!("the abandoned claim was not restored")
            };
            assert_eq!((revision, token.refresh.as_str()), (claim + 1, "original"));
            std::fs::remove_dir_all(&home).unwrap();
        });
}

#[test]
fn a_refresh_token_the_provider_answered_is_never_sent_again() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let home = scratch_home();
            let (reply, response) = oneshot::channel();
            let host = Arc::new(RenewalHost {
                response: Slot::new(Some(response)),
                exchange_home: Some(home.clone()),
                expires_in: Some(60),
                ..RenewalHost::default()
            });
            let subscription =
                ClaudeSubscription::new(host.clone(), "test", ClaudeSubscriptionConfig::default())
                    .unwrap();
            let expired = State::Ready {
                token: token("expired", 0),
                identity: identity(),
            };
            subscription.save(0, expired).await.unwrap();
            reply.send(()).unwrap();
            let rejected = subscription.headers().await.unwrap_err();
            assert_eq!(
                rejected.reason(),
                ClaudeSubscriptionError::Invalid.to_string()
            );
            let error = subscription.headers().await.unwrap_err();
            assert_eq!(
                error.reason(),
                ClaudeSubscriptionError::ExchangeUncertain.to_string()
            );
            std::fs::remove_dir_all(&home).unwrap();
        });
}

#[test]
fn a_held_home_account_reports_its_hold() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let home = scratch_home();
            HomeHost::at(&home)
                .subscription("claude/acct".into())
                .unwrap()
                .save(0, State::AccountOnHold)
                .await
                .unwrap();
            let error = HomeOnly::at(&home, Some("acct"))
                .unwrap()
                .headers()
                .await
                .unwrap_err();
            let hold = ClaudeSubscriptionError::AccountOnHold.to_string();
            assert!(error.reason().ends_with(&hold), "{error}");
            std::fs::remove_dir_all(&home).unwrap();
        });
}

#[test]
fn a_named_client_holds_the_account_and_organization_it_opened_on() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let home = scratch_home();
            let stored = HomeHost::at(&home)
                .subscription("claude/acct".into())
                .unwrap();
            let login = |access: &str, account: &str, organization: &str| State::Ready {
                token: token(access, now() + 3_600_000),
                identity: ClaudeIdentity {
                    account: account.into(),
                    organization: organization.into(),
                },
            };
            let session = HomeOnly::at(&home, Some("acct")).unwrap();
            async fn bearer(client: &HomeOnly) -> Result<String, crate::ClaudeAuthUnavailable> {
                let headers = client.headers().await?;
                Ok(headers[AUTHORIZATION].to_str().unwrap().to_owned())
            }
            let mut revision = stored
                .save(0, login("first", "account", "org"))
                .await
                .unwrap();
            assert_eq!(bearer(&session).await.unwrap(), "Bearer first");
            revision = stored
                .save(revision, login("refreshed", "account", "org"))
                .await
                .unwrap();
            assert_eq!(bearer(&session).await.unwrap(), "Bearer refreshed");
            for (account, organization) in [("other", "org"), ("account", "other")] {
                revision = stored
                    .save(revision, login("moved", account, organization))
                    .await
                    .unwrap();
                let refused = bearer(&session).await.unwrap_err();
                assert!(refused.is_account_changed(), "{refused}");
            }
            let later = HomeOnly::at(&home, Some("acct")).unwrap();
            assert_eq!(bearer(&later).await.unwrap(), "Bearer moved");

            stored
                .save(revision, login("back", "account", "org"))
                .await
                .unwrap();
            assert_eq!(bearer(&session).await.unwrap(), "Bearer back");
            assert!(bearer(&later).await.unwrap_err().is_account_changed());
            let held = |account: &str| {
                let identity = ClaudeIdentity {
                    account: account.into(),
                    organization: "org".into(),
                };
                HomeOnly::held(&home, "acct", identity).unwrap()
            };
            let refused = bearer(&held("other")).await.unwrap_err();
            assert!(refused.is_account_changed(), "{refused}");
            assert_eq!(bearer(&held("account")).await.unwrap(), "Bearer back");
            std::fs::remove_dir_all(&home).unwrap();
        });
}

#[test]
fn a_named_client_rejects_another_account_before_refreshing_or_mutating_its_slot() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let home = scratch_home();
            let stored = HomeHost::at(&home)
                .subscription("claude/acct".into())
                .unwrap();
            let identity_a = identity();
            let identity_b = ClaudeIdentity {
                account: "other".into(),
                organization: "org".into(),
            };
            let mut expired_b = token("other-expired", 0);
            expired_b.refresh_expires_at = Some(0);
            let rev_a = stored
                .save(
                    0,
                    State::Ready {
                        token: token("first", now() + 3_600_000),
                        identity: identity_a.clone(),
                    },
                )
                .await
                .unwrap();

            let session = HomeOnly::at(&home, Some("acct")).unwrap();
            let first_headers = session.headers().await.unwrap();
            assert_eq!(first_headers[AUTHORIZATION], "Bearer first");

            let rev_b = stored
                .save(
                    rev_a,
                    State::Ready {
                        token: expired_b.clone(),
                        identity: identity_b.clone(),
                    },
                )
                .await
                .unwrap();
            let refused = session.headers().await.unwrap_err();
            assert!(refused.is_account_changed(), "{refused}");
            let (revision, state) = stored.load().await.unwrap();
            assert_eq!(revision, rev_b);
            assert!(matches!(
                state,
                State::Ready { ref identity, .. } if *identity == identity_b
            ));

            let held = HomeOnly::held(&home, "acct", identity_a.clone()).unwrap();
            let refused = held.headers().await.unwrap_err();
            assert!(refused.is_account_changed(), "{refused}");
            assert_eq!(stored.load().await.unwrap().0, rev_b);

            let rev_val = stored
                .save(
                    rev_b,
                    State::Validating {
                        token: expired_b,
                        prior: Some(identity_b.clone()),
                    },
                )
                .await
                .unwrap();
            let refused = session.headers().await.unwrap_err();
            assert!(refused.is_account_changed(), "{refused}");
            assert_eq!(stored.load().await.unwrap().0, rev_val);

            let rev_exch = stored
                .save(
                    rev_val,
                    State::Exchanging {
                        restore: Some(Restore {
                            token: token("other-fresh", now() + 3_600_000),
                            identity: identity_b.clone(),
                        }),
                    },
                )
                .await
                .unwrap();
            let refused = session.headers().await.unwrap_err();
            assert!(refused.is_account_changed(), "{refused}");
            assert_eq!(stored.load().await.unwrap().0, rev_exch);

            let rev_rec = stored
                .save(
                    rev_exch,
                    State::Ready {
                        token: token("first", now() + 3_600_000),
                        identity: identity_b.clone(),
                    },
                )
                .await
                .unwrap();
            let refused = session
                .recover_unauthorized(&first_headers)
                .await
                .unwrap_err();
            assert!(refused.is_account_changed(), "{refused}");
            let (revision, state) = stored.load().await.unwrap();
            assert_eq!(revision, rev_rec);
            assert!(matches!(
                state,
                State::Ready { ref token, ref identity }
                    if *identity == identity_b && token.expires_at > 0
            ));

            std::fs::remove_dir_all(&home).unwrap();
        });
}

#[test]
fn identity_checked_resolution_sends_no_refresh_and_does_not_poison_shared_subscription() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let (subscription, host, reply) = expired_subscription(None).await;
            let identity_a = ClaudeIdentity {
                account: "other".into(),
                organization: "org".into(),
            };
            let identity_b = identity();
            let rev_ready = host.stored.read(|stored| stored.revision);

            assert_eq!(
                subscription.resolve_headers(Some(&identity_a)).await,
                Err(ResolveError::AccountChanged)
            );
            assert!(!host.requested.is_fired());
            assert_eq!(host.stored.read(|stored| stored.revision), rev_ready);

            let rev_val = subscription
                .save(
                    rev_ready,
                    State::Validating {
                        token: token("other-validating", now() + 3_600_000),
                        prior: Some(identity_b.clone()),
                    },
                )
                .await
                .unwrap();
            assert_eq!(
                subscription.resolve_headers(Some(&identity_a)).await,
                Err(ResolveError::AccountChanged)
            );
            assert!(!host.requested.is_fired());
            assert_eq!(host.stored.read(|stored| stored.revision), rev_val);

            let rev_unvalidated = subscription
                .save(
                    rev_val,
                    State::Validating {
                        token: token("unvalidated", 0),
                        prior: None,
                    },
                )
                .await
                .unwrap();
            assert_eq!(
                subscription.resolve_headers(Some(&identity_a)).await,
                Err(ResolveError::Subscription(
                    ClaudeSubscriptionError::LoginRequired
                ))
            );
            assert!(!host.requested.is_fired());
            assert_eq!(host.stored.read(|stored| stored.revision), rev_unvalidated);

            subscription
                .save(
                    rev_unvalidated,
                    State::Ready {
                        token: token("expired", 0),
                        identity: identity_b.clone(),
                    },
                )
                .await
                .unwrap();

            let mut renewing_b = Box::pin(subscription.resolve_headers(Some(&identity_b)));
            nanocode_sync::select! {
                _ = renewing_b.as_mut() => panic!("renewal has not returned yet"),
                () = host.requested.wait() => (),
            }
            assert_eq!(
                subscription
                    .resolve_headers(Some(&identity_a))
                    .now_or_never(),
                Some(Err(ResolveError::AccountChanged))
            );
            reply.send(()).unwrap();
            let (headers, resolved) = renewing_b.await.unwrap();
            assert_eq!(headers[AUTHORIZATION], "Bearer renewed");
            assert_eq!(resolved, identity_b);
        });
}

#[test]
fn a_saved_login_names_its_identity_only_once_it_has_one() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let home = scratch_home();
            let named = || claude_home_identity(&home, "acct").unwrap();
            assert_eq!(named(), None);
            let stored = HomeHost::at(&home)
                .subscription("claude/acct".into())
                .unwrap();
            let fresh = || token("fresh", now() + 3_600_000);
            let mut revision = 0;
            for (state, identity) in [
                (
                    State::Pending {
                        verifier: "verifier".into(),
                        state: "state".into(),
                        redirect: "https://localhost/callback".into(),
                        expires_at: now() + 60_000,
                    },
                    None,
                ),
                (State::Exchanging { restore: None }, None),
                (
                    State::Validating {
                        token: fresh(),
                        prior: None,
                    },
                    None,
                ),
                (
                    State::Ready {
                        token: fresh(),
                        identity: identity(),
                    },
                    Some(identity()),
                ),
                (
                    State::Exchanging {
                        restore: Some(Restore {
                            token: fresh(),
                            identity: identity(),
                        }),
                    },
                    Some(identity()),
                ),
                (
                    State::Validating {
                        token: fresh(),
                        prior: Some(identity()),
                    },
                    Some(identity()),
                ),
                (State::AccountOnHold, None),
                (State::SignedOut, None),
            ] {
                revision = stored.save(revision, state).await.unwrap();
                assert_eq!(named(), identity);
            }
            assert_eq!(claude_home_identity(&home, "other").unwrap(), None);
            std::fs::remove_dir_all(&home).unwrap();
        });
}

#[test]
fn a_process_shares_one_subscription_per_home_account() {
    let home = std::env::temp_dir().join(format!("nc-claude-{}", nanocode_platform::uuid_v4()));
    let shared = |key: &str| HomeHost::at(&home).subscription(key.into()).unwrap();
    let first = shared("claude/acct");
    assert!(Arc::ptr_eq(&first.inner, &shared("claude/acct").inner));
    assert!(!Arc::ptr_eq(&first.inner, &shared("claude/other").inner));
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
            let headers = subscription.headers().await.unwrap();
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
