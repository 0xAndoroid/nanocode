use super::{Auth, Clock, DONE, Ended, Endpoint, MODEL, Route, epoch, event_stream};
use crate::rng::Rng;
use nanocode::{
    Nanocode, PromptRequest, Thinking, Tools,
    antigravity::{AntigravityHarness, GoogleBuilder},
    durability::MemoryStore,
};
use nanocode_agent_core::events::{AgentEvent, AgentEventKind};
use nanocode_backend_antigravity_client::{
    BodyFacts, Client, ClientError, ContentsBody, Failure, RetryPolicy, SubscriptionAuth,
    SubscriptionCredentials, SubscriptionStorage, SubscriptionStore,
};
use nanocode_http::layer::{self, BoxFuture, Request, Response};
use nanocode_http::types::{HeaderMap, StatusCode};
use nanocode_sync::future::{Either, join, select};
use nanocode_sync::{Atom, Signal};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const TOKEN_LIFETIME_SECS: u64 = 3600;
const SHORT_TOKEN_LIFETIME_SECS: u64 = 30;
const EXPIRED_OFFSET_SECS: u64 = 10;
const TIMEOUT_DELAY_SECS: u64 = 35;
const PEER_COMMIT_DELAY_MS: u64 = 60;
const FOLLOW_SETTLE_MS: u64 = 1;
const CONNECTION_NOTICE: &str = "antigravity-connection-fresh";

#[derive(Clone)]
struct ReadGate {
    entered: Arc<Signal>,
    release: Arc<Signal>,
}

#[derive(Default)]
struct SimStorage {
    bytes: Atom<Option<Vec<u8>>>,
    reads: AtomicU64,
    read_gate: Atom<Option<ReadGate>>,
}

impl SimStorage {
    fn new(credentials: &SubscriptionCredentials) -> Arc<Self> {
        let encoded = serde_json::to_vec(credentials).expect("credentials encode as json");
        Arc::new(Self {
            bytes: Atom::new(Some(encoded)),
            reads: AtomicU64::new(0),
            read_gate: Atom::new(None),
        })
    }

    fn store(self: &Arc<Self>) -> SubscriptionStore {
        SubscriptionStore::new(PathBuf::from("/sim/antigravity-subscription.json"))
            .with_storage(Arc::clone(self) as Arc<dyn SubscriptionStorage>)
    }

    fn reads(&self) -> u64 {
        self.reads.load(Ordering::Acquire)
    }

    fn arm_read_gate(&self, entered: Arc<Signal>, release: Arc<Signal>) {
        self.read_gate.set(Some(ReadGate { entered, release }));
    }

    fn snapshot(&self) -> Result<SubscriptionCredentials, String> {
        let bytes = self
            .bytes
            .read(Clone::clone)
            .ok_or_else(|| "missing simulated subscription credentials".to_owned())?;
        serde_json::from_slice(&bytes)
            .map_err(|_| "corrupt simulated subscription credentials".to_owned())
    }
}

impl SubscriptionStorage for SimStorage {
    fn read<'a>(&'a self, _path: &'a Path) -> BoxFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(async move {
            self.reads.fetch_add(1, Ordering::AcqRel);
            if let Some(gate) = self.read_gate.update(Option::take) {
                gate.entered.fire();
                gate.release.wait().await;
            }
            self.bytes
                .read(Clone::clone)
                .ok_or_else(|| "missing simulated subscription credentials".to_owned())
        })
    }

    fn write<'a>(&'a self, _path: &'a Path, bytes: Vec<u8>) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            self.bytes.set(Some(bytes));
            Ok(())
        })
    }

    fn compare_and_swap<'a>(
        &'a self,
        _path: &'a Path,
        expected: SubscriptionCredentials,
        bytes: Vec<u8>,
    ) -> BoxFuture<'a, Result<bool, String>> {
        Box::pin(async move {
            self.bytes.update(|slot| {
                let Some(current_bytes) = slot.as_ref() else {
                    return Err("missing simulated subscription credentials".to_owned());
                };
                let current: SubscriptionCredentials = serde_json::from_slice(current_bytes)
                    .map_err(|_| "corrupt simulated subscription credentials".to_owned())?;
                let proposed: SubscriptionCredentials = serde_json::from_slice(&bytes)
                    .map_err(|_| "invalid proposed credentials".to_owned())?;
                if current != expected && current != proposed {
                    return Ok(false);
                }
                *slot = Some(bytes.clone());
                Ok(true)
            })
        })
    }
}

fn now_secs() -> u64 {
    nanocode_platform::unix_millis() / 1000
}

fn make_credentials(
    access_token: &str,
    refresh_token: &str,
    expires_at: u64,
    project: &str,
) -> SubscriptionCredentials {
    SubscriptionCredentials {
        access_token: access_token.to_owned(),
        refresh_token: refresh_token.to_owned(),
        expires_at,
        project: project.to_owned(),
        subject: Some("simulated-account".to_owned()),
    }
}

fn token_response_with_expiry(
    access_token: &str,
    refresh_token: Option<&str>,
    expires_in: u64,
) -> Response {
    let mut payload = json!({
        "access_token": access_token,
        "expires_in": expires_in,
        "token_type": "Bearer",
    });
    if let Some(refresh_token) = refresh_token {
        payload["refresh_token"] = Value::String(refresh_token.to_owned());
    }
    json_response(StatusCode::OK, payload.to_string())
}

fn token_response(access_token: &str, refresh_token: Option<&str>) -> Response {
    token_response_with_expiry(access_token, refresh_token, TOKEN_LIFETIME_SECS)
}

fn json_response(status: StatusCode, body: String) -> Response {
    Response::new(
        status,
        HeaderMap::new(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

#[derive(Clone)]
enum ScriptedReply {
    Token {
        access_token: String,
        refresh_token: Option<String>,
    },
    TokenWithExpiry {
        access_token: String,
        refresh_token: Option<String>,
        expires_in: u64,
    },
    TransportError(String),
    StreamError(String),
    Timeout,
    HttpStatus {
        status: u16,
        body: String,
    },
    InvalidJson,
    HoldThenToken {
        entered: Arc<Signal>,
        release: Arc<Signal>,
        access_token: String,
        refresh_token: Option<String>,
        expires_in: u64,
    },
    HoldThenInvalidGrant {
        entered: Arc<Signal>,
        release: Arc<Signal>,
    },
    DelayThenToken {
        delay_ms: u64,
        access_token: String,
        refresh_token: Option<String>,
    },
    HoldForever {
        entered: Arc<Signal>,
    },
}

#[derive(Clone)]
enum ScriptedApiReply {
    Ok,
    UnauthorizedThenSave {
        store: SubscriptionStore,
        replacement: SubscriptionCredentials,
    },
    Catalog {
        web_search_model: String,
    },
}

#[derive(Clone)]
struct CapturedApi {
    authorization: Option<String>,
    project: Option<String>,
    model: Option<String>,
}

struct MockOAuthSender {
    replies: Atom<VecDeque<ScriptedReply>>,
    api_replies: Atom<VecDeque<ScriptedApiReply>>,
    token_calls: AtomicU64,
    api_calls: Atom<Vec<CapturedApi>>,
}

impl MockOAuthSender {
    fn new(replies: impl IntoIterator<Item = ScriptedReply>) -> Arc<Self> {
        Arc::new(Self {
            replies: Atom::new(replies.into_iter().collect()),
            api_replies: Atom::new(VecDeque::new()),
            token_calls: AtomicU64::new(0),
            api_calls: Atom::new(Vec::new()),
        })
    }

    fn push(&self, reply: ScriptedReply) {
        self.replies.update(|queue| queue.push_back(reply.clone()));
    }

    fn push_api(&self, reply: ScriptedApiReply) {
        self.api_replies
            .update(|queue| queue.push_back(reply.clone()));
    }

    fn token_calls(&self) -> u64 {
        self.token_calls.load(Ordering::Acquire)
    }

    fn last_api(&self) -> Option<CapturedApi> {
        self.api_calls.read(|calls| calls.last().cloned())
    }
}

impl layer::Sender for MockOAuthSender {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, layer::Error>> {
        Box::pin(async move {
            if !request.url.contains("oauth2.googleapis.com/token") {
                return self.handle_api(request).await;
            }
            self.token_calls.fetch_add(1, Ordering::AcqRel);
            let reply = self
                .replies
                .update(VecDeque::pop_front)
                .ok_or_else(|| layer::Error::new("unexpected extra token request"))?;
            execute_reply(reply).await
        })
    }
}

impl MockOAuthSender {
    async fn handle_api(&self, request: Request) -> Result<Response, layer::Error> {
        let authorization = request
            .headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let bytes = request.body.collect().await?;
        let parsed = serde_json::from_slice::<Value>(&bytes).ok();
        let project = parsed
            .as_ref()
            .and_then(|value| value.get("project"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let model = parsed
            .as_ref()
            .and_then(|value| value.get("model"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        self.api_calls.update(|calls| {
            calls.push(CapturedApi {
                authorization: authorization.clone(),
                project: project.clone(),
                model: model.clone(),
            });
        });
        if let Some(scripted) = self.api_replies.update(VecDeque::pop_front) {
            match scripted {
                ScriptedApiReply::Ok => {}
                ScriptedApiReply::UnauthorizedThenSave { store, replacement } => {
                    store.save(&replacement).await.map_err(layer::Error::new)?;
                    return Ok(json_response(
                        StatusCode::UNAUTHORIZED,
                        json!({"error": {"message": "unauthorized"}}).to_string(),
                    ));
                }
                ScriptedApiReply::Catalog { web_search_model } => {
                    return Ok(json_response(
                        StatusCode::OK,
                        json!({"webSearchModelIds": [web_search_model]}).to_string(),
                    ));
                }
            }
        }
        let payload = json!({
            "response": {
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": DONE}]},
                    "finishReason": "STOP"
                }]
            }
        });
        if request.url.contains("streamGenerateContent") {
            let line = format!("data: {payload}\n\n");
            return Ok(Response::new(
                StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(line.into_bytes()) },
                )),
            ));
        }
        Ok(json_response(StatusCode::OK, payload.to_string()))
    }
}

async fn execute_reply(reply: ScriptedReply) -> Result<Response, layer::Error> {
    match reply {
        ScriptedReply::Token {
            access_token,
            refresh_token,
        } => Ok(token_response(&access_token, refresh_token.as_deref())),
        ScriptedReply::TokenWithExpiry {
            access_token,
            refresh_token,
            expires_in,
        } => Ok(token_response_with_expiry(
            &access_token,
            refresh_token.as_deref(),
            expires_in,
        )),
        ScriptedReply::TransportError(detail) => Err(layer::Error::new(detail)),
        ScriptedReply::StreamError(detail) => Ok(Response::new(
            StatusCode::OK,
            HeaderMap::new(),
            Box::pin(nanocode_sync::stream::once(async move {
                Err(layer::Error::new(detail))
            })),
        )),
        ScriptedReply::Timeout => {
            nanocode_platform::sleep(Duration::from_secs(TIMEOUT_DELAY_SECS)).await;
            Ok(token_response("late-token", None))
        }
        ScriptedReply::HttpStatus { status, body } => {
            let status = StatusCode::from_u16(status).expect("valid http status");
            Ok(json_response(status, body))
        }
        ScriptedReply::InvalidJson => Ok(json_response(
            StatusCode::OK,
            "<html>captive portal</html>".to_owned(),
        )),
        ScriptedReply::HoldThenToken {
            entered,
            release,
            access_token,
            refresh_token,
            expires_in,
        } => {
            entered.fire();
            release.wait().await;
            Ok(token_response_with_expiry(
                &access_token,
                refresh_token.as_deref(),
                expires_in,
            ))
        }
        ScriptedReply::HoldThenInvalidGrant { entered, release } => {
            entered.fire();
            release.wait().await;
            Ok(json_response(
                StatusCode::BAD_REQUEST,
                json!({
                    "error": "invalid_grant",
                    "error_description": "refresh token rotated by another session"
                })
                .to_string(),
            ))
        }
        ScriptedReply::DelayThenToken {
            delay_ms,
            access_token,
            refresh_token,
        } => {
            nanocode_platform::sleep(Duration::from_millis(delay_ms)).await;
            Ok(token_response(&access_token, refresh_token.as_deref()))
        }
        ScriptedReply::HoldForever { entered } => {
            entered.fire();
            let never = Signal::new();
            never.wait().await;
            Ok(token_response("unreachable", None))
        }
    }
}

async fn check_pre_refresh_reload() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-v1", "rt-v1", expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let sender = MockOAuthSender::new([ScriptedReply::Token {
        access_token: "at-v2".to_owned(),
        refresh_token: Some("rt-v2".to_owned()),
    }]);
    let session_a = store
        .load_auth(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .await?;
    let session_b = store
        .load_auth(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .await?;
    let token_b = session_b.token().await?;
    if token_b != "at-v2" {
        return Err(format!(
            "pre-refresh: session B got {token_b:?}, expected at-v2"
        ));
    }
    let token_a = session_a.token().await?;
    if token_a != "at-v2" {
        return Err(format!(
            "pre-refresh: session A got {token_a:?}, expected at-v2"
        ));
    }
    if sender.token_calls() != 1 {
        return Err(format!(
            "pre-refresh: expected 1 OAuth refresh call, saw {}",
            sender.token_calls()
        ));
    }
    Ok(())
}

async fn check_concurrent_cas() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-v1", "rt-v1", expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let a_entered = Arc::new(Signal::new());
    let release_a = Arc::new(Signal::new());
    let sender_a = MockOAuthSender::new([ScriptedReply::HoldThenToken {
        entered: Arc::clone(&a_entered),
        release: Arc::clone(&release_a),
        access_token: "at-loser".to_owned(),
        refresh_token: None,
        expires_in: TOKEN_LIFETIME_SECS,
    }]);
    let sender_b = MockOAuthSender::new([ScriptedReply::Token {
        access_token: "at-winner".to_owned(),
        refresh_token: Some("rt-winner".to_owned()),
    }]);
    let session_a = store
        .load_auth(Arc::clone(&sender_a) as Arc<dyn layer::Sender>)
        .await?;
    let session_b = store
        .load_auth(Arc::clone(&sender_b) as Arc<dyn layer::Sender>)
        .await?;
    let task_a = session_a.token();
    let task_b = async {
        a_entered.wait().await;
        let result = session_b.token().await;
        release_a.fire();
        result
    };
    let (res_a, res_b) = join(task_a, task_b).await;
    let token_b = res_b.map_err(|error| format!("cas race session B failed: {error}"))?;
    if token_b != "at-winner" {
        return Err(format!(
            "cas race: session B got {token_b:?}, expected at-winner"
        ));
    }
    let token_a = res_a.map_err(|error| format!("cas race session A failed: {error}"))?;
    if token_a != "at-winner" {
        return Err(format!(
            "cas race: session A got {token_a:?}, expected at-winner"
        ));
    }
    let follow = session_a
        .token()
        .await
        .map_err(|error| format!("cas race follow-up failed: {error}"))?;
    if follow != "at-winner" {
        return Err(format!(
            "cas race follow-up got {follow:?}, expected at-winner"
        ));
    }
    Ok(())
}

async fn check_cas_preserves_rotated_refresh_token() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-v1", "rt-v1", expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let a_entered = Arc::new(Signal::new());
    let release_a = Arc::new(Signal::new());
    let sender_a = MockOAuthSender::new([ScriptedReply::HoldThenToken {
        entered: Arc::clone(&a_entered),
        release: Arc::clone(&release_a),
        access_token: "at-rotated-a".to_owned(),
        refresh_token: Some("rt-rotated-a".to_owned()),
        expires_in: TOKEN_LIFETIME_SECS,
    }]);
    let sender_b = MockOAuthSender::new([ScriptedReply::Token {
        access_token: "at-unrotated-b".to_owned(),
        refresh_token: None,
    }]);
    let session_a = store
        .load_auth(Arc::clone(&sender_a) as Arc<dyn layer::Sender>)
        .await?;
    let session_b = store
        .load_auth(Arc::clone(&sender_b) as Arc<dyn layer::Sender>)
        .await?;
    let task_a = session_a.token();
    let task_b = async {
        a_entered.wait().await;
        let result = session_b.token().await;
        release_a.fire();
        result
    };
    let (res_a, res_b) = join(task_a, task_b).await;
    let _ = res_b.map_err(|error| format!("cas rotation session B failed: {error}"))?;
    let token_a = res_a.map_err(|error| format!("cas rotation session A failed: {error}"))?;
    if token_a != "at-rotated-a" {
        return Err(format!(
            "cas rotation: session A got {token_a:?}, expected at-rotated-a"
        ));
    }
    let saved = storage.snapshot()?;
    if saved.refresh_token != "rt-rotated-a" {
        return Err(format!(
            "cas rotation: disk kept {:?}, expected rotated rt-rotated-a",
            saved.refresh_token
        ));
    }
    check_cas_newer_rotation_wins().await
}

async fn check_cas_newer_rotation_wins() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-v1", "rt-v1", expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let a_entered = Arc::new(Signal::new());
    let release_a = Arc::new(Signal::new());
    let sender_a = MockOAuthSender::new([ScriptedReply::HoldThenToken {
        entered: Arc::clone(&a_entered),
        release: Arc::clone(&release_a),
        access_token: "at-newer-r2".to_owned(),
        refresh_token: Some("rt-newer-r2".to_owned()),
        expires_in: TOKEN_LIFETIME_SECS + 60,
    }]);
    let sender_b = MockOAuthSender::new([ScriptedReply::TokenWithExpiry {
        access_token: "at-older-r1".to_owned(),
        refresh_token: Some("rt-older-r1".to_owned()),
        expires_in: TOKEN_LIFETIME_SECS,
    }]);
    let session_a = store
        .load_auth(Arc::clone(&sender_a) as Arc<dyn layer::Sender>)
        .await?;
    let session_b = store
        .load_auth(Arc::clone(&sender_b) as Arc<dyn layer::Sender>)
        .await?;
    let task_a = session_a.token();
    let task_b = async {
        a_entered.wait().await;
        let result = session_b.token().await;
        release_a.fire();
        result
    };
    let (res_a, res_b) = join(task_a, task_b).await;
    let _ = res_b.map_err(|error| format!("newer rotation session B failed: {error}"))?;
    let token_a = res_a.map_err(|error| format!("newer rotation session A failed: {error}"))?;
    if token_a != "at-newer-r2" {
        return Err(format!(
            "newer rotation: session A got {token_a:?}, expected at-newer-r2"
        ));
    }
    let saved = storage.snapshot()?;
    if saved.refresh_token != "rt-newer-r2" {
        return Err(format!(
            "newer rotation: disk kept {:?}, expected rt-newer-r2",
            saved.refresh_token
        ));
    }
    Ok(())
}

async fn check_concurrent_rotation_invalid_grant() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-v1", "rt-v1", expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let a_entered = Arc::new(Signal::new());
    let release_a = Arc::new(Signal::new());
    let sender_a = MockOAuthSender::new([ScriptedReply::HoldThenInvalidGrant {
        entered: Arc::clone(&a_entered),
        release: Arc::clone(&release_a),
    }]);
    let sender_b = MockOAuthSender::new([ScriptedReply::Token {
        access_token: "at-rotated".to_owned(),
        refresh_token: Some("rt-rotated".to_owned()),
    }]);
    let session_a = store
        .load_auth(Arc::clone(&sender_a) as Arc<dyn layer::Sender>)
        .await?;
    let session_b = store
        .load_auth(Arc::clone(&sender_b) as Arc<dyn layer::Sender>)
        .await?;
    let task_a = session_a.token();
    let task_b = async {
        a_entered.wait().await;
        let result = session_b.token().await;
        release_a.fire();
        result
    };
    let (res_a, res_b) = join(task_a, task_b).await;
    let token_b = res_b.map_err(|error| format!("rotation session B failed: {error}"))?;
    let token_a = res_a.map_err(|error| format!("rotation session A failed: {error}"))?;
    if token_a != "at-rotated" || token_b != "at-rotated" {
        return Err(format!(
            "rotation race: expected at-rotated for both, got A={token_a:?} B={token_b:?}"
        ));
    }
    Ok(())
}

async fn check_invalid_grant_race_before_peer_commit() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-v1", "rt-v1", expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let sender_a = MockOAuthSender::new([ScriptedReply::HttpStatus {
        status: 400,
        body: json!({
            "error": "invalid_grant",
            "error_description": "single-use refresh token already consumed"
        })
        .to_string(),
    }]);
    let sender_b = MockOAuthSender::new([ScriptedReply::DelayThenToken {
        delay_ms: PEER_COMMIT_DELAY_MS,
        access_token: "at-peer-committed".to_owned(),
        refresh_token: Some("rt-peer-committed".to_owned()),
    }]);
    let session_a = store
        .load_auth(Arc::clone(&sender_a) as Arc<dyn layer::Sender>)
        .await?;
    let session_b = store
        .load_auth(Arc::clone(&sender_b) as Arc<dyn layer::Sender>)
        .await?;
    let (res_a, res_b) = join(session_a.token(), session_b.token()).await;
    let token_b =
        res_b.map_err(|error| format!("premature invalid_grant peer B failed: {error}"))?;
    let token_a =
        res_a.map_err(|error| format!("premature invalid_grant peer A failed: {error}"))?;
    if token_a != "at-peer-committed" || token_b != "at-peer-committed" {
        return Err(format!(
            "premature invalid_grant: expected at-peer-committed, got A={token_a:?} B={token_b:?}"
        ));
    }
    Ok(())
}

fn check_transient_error(
    label: &str,
    error: &str,
    expected_fragment: &str,
    secret: &str,
) -> Result<(), String> {
    if !error.contains(expected_fragment) {
        return Err(format!(
            "transient {label}: expected {expected_fragment:?} in {error:?}"
        ));
    }
    if error.contains(secret) {
        return Err(format!("transient {label}: leaked secret in {error:?}"));
    }
    if error.to_ascii_lowercase().contains("sign in again") {
        return Err(format!(
            "transient {label}: error demanded sign-in: {error:?}"
        ));
    }
    let client_error = ClientError::SubscriptionAuth(error.to_owned());
    if client_error.failure() == Failure::Reauth {
        return Err(format!(
            "transient {label}: classified as Failure::Reauth: {error:?}"
        ));
    }
    if client_error
        .to_string()
        .to_ascii_lowercase()
        .contains("sign in again")
    {
        return Err(format!(
            "transient {label}: Display demanded sign-in: {client_error}"
        ));
    }
    Ok(())
}

async fn check_transient_and_invalid_grant(rng: &mut Rng) -> Result<(), String> {
    let secret = "rt-secret-refresh-token-value";
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-secret-1", secret, expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let mut cases = vec![
        (
            "transport",
            "connection reset",
            ScriptedReply::TransportError(format!("connection reset sending {secret}")),
        ),
        (
            "stream",
            "stream broken",
            ScriptedReply::StreamError(format!("stream broken with {secret}")),
        ),
        ("timeout", "timed out", ScriptedReply::Timeout),
        (
            "http-429",
            "429",
            ScriptedReply::HttpStatus {
                status: 429,
                body: json!({
                    "error": "temporarily_unavailable",
                    "error_description": format!("rate limited {secret}")
                })
                .to_string(),
            },
        ),
        (
            "http-503",
            "503",
            ScriptedReply::HttpStatus {
                status: 503,
                body: json!({
                    "error": "server_error",
                    "error_description": "backend unavailable"
                })
                .to_string(),
            },
        ),
        ("invalid-json", "invalid JSON", ScriptedReply::InvalidJson),
    ];
    for i in (1..cases.len()).rev() {
        let j = usize::try_from(rng.below(u64::try_from(i + 1).expect("fits u64")))
            .expect("fits usize");
        cases.swap(i, j);
    }
    let sender = MockOAuthSender::new(cases.iter().map(|(_, _, reply)| reply.clone()));
    sender.push(ScriptedReply::Token {
        access_token: "at-recovered".to_owned(),
        refresh_token: Some("rt-recovered".to_owned()),
    });
    let auth = store
        .load_auth(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .await?;
    for (label, fragment, _) in &cases {
        let Err(error) = auth.token().await else {
            return Err(format!("transient {label}: expected error, got Ok"));
        };
        check_transient_error(label, &error, fragment, secret)?;
    }
    let recovered = auth
        .token()
        .await
        .map_err(|error| format!("transient recovery failed: {error}"))?;
    if recovered != "at-recovered" {
        return Err(format!(
            "transient recovery got {recovered:?}, expected at-recovered"
        ));
    }
    check_real_invalid_grant(&auth, &sender).await
}

async fn check_real_invalid_grant(
    auth: &SubscriptionAuth,
    sender: &MockOAuthSender,
) -> Result<(), String> {
    auth.invalidate("at-recovered");
    sender.push(ScriptedReply::HttpStatus {
        status: 400,
        body: json!({
            "error": "invalid_grant",
            "error_description": "Token has been expired or revoked."
        })
        .to_string(),
    });
    let Err(first_error) = auth.token().await else {
        return Err("real invalid_grant: expected error, got Ok".to_owned());
    };
    if !first_error.contains("invalid_grant") {
        return Err(format!(
            "real invalid_grant: missing invalid_grant in {first_error:?}"
        ));
    }
    let client_error = ClientError::SubscriptionAuth(first_error);
    if client_error.failure() != Failure::Reauth {
        return Err(format!(
            "real invalid_grant: expected Failure::Reauth, got {:?}",
            client_error.failure()
        ));
    }
    if !client_error.to_string().contains("sign in again") {
        return Err(format!(
            "real invalid_grant: expected sign-in hint in {client_error}"
        ));
    }
    let calls_after_first = sender.token_calls();
    if auth.token().await.is_ok() {
        return Err("real invalid_grant: expected latched error on second call".to_owned());
    }
    if sender.token_calls() != calls_after_first {
        return Err("real invalid_grant: retried revoked token without disk change".to_owned());
    }
    Ok(())
}

async fn check_cancellation() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-v1", "rt-v1", expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let entered = Arc::new(Signal::new());
    let sender = MockOAuthSender::new([
        ScriptedReply::HoldForever {
            entered: Arc::clone(&entered),
        },
        ScriptedReply::Token {
            access_token: "at-after-cancel".to_owned(),
            refresh_token: Some("rt-after-cancel".to_owned()),
        },
    ]);
    let auth = store
        .load_auth(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .await?;
    {
        let token_fut = pin!(auth.token());
        let entered_fut = pin!(entered.wait());
        let Either::Right(((), _)) = select(token_fut, entered_fut).await else {
            return Err("sequential cancel: blocked refresh finished unexpectedly".to_owned());
        };
    }
    let next = auth.token().await;
    let recovered = match next {
        Ok(token) => token,
        Err(error) if error.contains("timed out") => auth
            .token()
            .await
            .map_err(|retry_error| format!("sequential cancel retry failed: {retry_error}"))?,
        Err(error) => return Err(format!("sequential cancel did not recover: {error}")),
    };
    if recovered != "at-after-cancel" {
        return Err(format!(
            "sequential cancel got {recovered:?}, expected at-after-cancel"
        ));
    }
    check_cancel_keeps_rotated_token().await
}

async fn check_cancel_keeps_rotated_token() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-r0", "rt-r0", expired, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let entered = Arc::new(Signal::new());
    let release = Arc::new(Signal::new());
    let cancel_leader = Arc::new(Signal::new());
    let sender = MockOAuthSender::new([
        ScriptedReply::HoldThenToken {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            access_token: "at-r1".to_owned(),
            refresh_token: Some("rt-r1".to_owned()),
            expires_in: TOKEN_LIFETIME_SECS,
        },
        ScriptedReply::HttpStatus {
            status: 400,
            body: json!({
                "error": "invalid_grant",
                "error_description": "R0 was already rotated to R1"
            })
            .to_string(),
        },
    ]);
    let auth = store
        .load_auth(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .await?;
    let leader = async {
        let token_fut = pin!(auth.token());
        let cancel_fut = pin!(cancel_leader.wait());
        let _ = select(token_fut, cancel_fut).await;
    };
    let follower = async {
        entered.wait().await;
        let driver = async {
            nanocode_platform::sleep(Duration::from_millis(FOLLOW_SETTLE_MS)).await;
            cancel_leader.fire();
            nanocode_platform::sleep(Duration::from_millis(FOLLOW_SETTLE_MS)).await;
            release.fire();
        };
        let (result, ()) = join(auth.token(), driver).await;
        result
    };
    let ((), follower_result) = join(leader, follower).await;
    let token =
        follower_result.map_err(|error| format!("cancel rotation follower failed: {error}"))?;
    if token != "at-r1" {
        return Err(format!("cancel rotation got {token:?}, expected at-r1"));
    }
    if sender.token_calls() != 1 {
        return Err(format!(
            "cancel rotation issued {} OAuth POSTs, expected 1",
            sender.token_calls()
        ));
    }
    let saved = storage.snapshot()?;
    if saved.refresh_token != "rt-r1" {
        return Err(format!(
            "cancel rotation: disk kept {:?}, expected rotated rt-r1",
            saved.refresh_token
        ));
    }
    Ok(())
}

async fn check_ready_invalidate_race() -> Result<(), String> {
    let fresh = now_secs().saturating_add(TOKEN_LIFETIME_SECS);
    let initial = make_credentials("at-c0", "rt-c0", fresh, "proj-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let read_entered = Arc::new(Signal::new());
    let read_release = Arc::new(Signal::new());
    let sender = MockOAuthSender::new([ScriptedReply::Token {
        access_token: "at-c1".to_owned(),
        refresh_token: Some("rt-c1".to_owned()),
    }]);
    let auth = store
        .load_auth(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .await?;
    storage.arm_read_gate(Arc::clone(&read_entered), Arc::clone(&read_release));
    let caller_1 = auth.token();
    let caller_2 = async {
        read_entered.wait().await;
        auth.invalidate("at-c0");
        let releaser = async {
            nanocode_platform::sleep(Duration::from_millis(FOLLOW_SETTLE_MS)).await;
            read_release.fire();
        };
        let (result, ()) = join(auth.token(), releaser).await;
        result
    };
    let (res_1, res_2) = join(caller_1, caller_2).await;
    let tok_1 = res_1.map_err(|error| format!("ready invalidate caller 1 failed: {error}"))?;
    let tok_2 = res_2.map_err(|error| format!("ready invalidate caller 2 failed: {error}"))?;
    if tok_1 != "at-c1" || tok_2 != "at-c1" {
        return Err(format!(
            "ready invalidate race returned stale token: caller1={tok_1:?} caller2={tok_2:?}"
        ));
    }
    Ok(())
}

async fn check_login_recovery() -> Result<(), String> {
    let expired = now_secs().saturating_sub(EXPIRED_OFFSET_SECS);
    let initial = make_credentials("at-old", "rt-old", expired, "proj-old");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let sender = MockOAuthSender::new([ScriptedReply::HttpStatus {
        status: 400,
        body: json!({"error": "invalid_grant"}).to_string(),
    }]);
    let auth = store
        .load_auth(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .await?;
    let endpoint = Endpoint::for_subscription(&auth, Some("https://gemini.test"));
    let client = Client::new(endpoint, Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .with_retry(RetryPolicy::NONE);
    if client.generate(MODEL, r#"{"contents":[]}"#).await.is_ok() {
        return Err("login recovery: expected invalid_grant failure before /login".to_owned());
    }
    let fresh_expiry = now_secs().saturating_add(TOKEN_LIFETIME_SECS);
    let relogin = make_credentials("at-relogin", "rt-relogin", fresh_expiry, "proj-new");
    store.save(&relogin).await?;
    let reads_before = storage.reads();
    client
        .generate(MODEL, r#"{"contents":[]}"#)
        .await
        .map_err(|error| format!("login recovery from Failed failed: {error}"))?;
    let reads_delta = storage.reads().saturating_sub(reads_before);
    if reads_delta != 1 {
        return Err(format!(
            "login recovery generate made {reads_delta} store reads, expected 1"
        ));
    }
    let captured = sender
        .last_api()
        .ok_or_else(|| "login recovery: no API call recorded".to_owned())?;
    if captured.authorization.as_deref() != Some("Bearer at-relogin")
        || captured.project.as_deref() != Some("proj-new")
    {
        return Err(format!(
            "login recovery from Failed sent wrong auth/project: {:?} / {:?}",
            captured.authorization, captured.project
        ));
    }
    check_stream_contents_and_retry_project(&store, &storage, &client, &sender, fresh_expiry).await
}

async fn check_stream_contents_and_retry_project(
    store: &SubscriptionStore,
    storage: &SimStorage,
    client: &Client,
    sender: &MockOAuthSender,
    fresh_expiry: u64,
) -> Result<(), String> {
    let switched = make_credentials(
        "at-stream",
        "rt-stream",
        fresh_expiry.saturating_add(TOKEN_LIFETIME_SECS),
        "proj-stream",
    );
    store.save(&switched).await?;
    let body = ContentsBody::new(Arc::new(Vec::new()), None, "]}".to_owned());
    let facts = BodyFacts {
        thinking_level: false,
        trajectory: None,
    };
    let reads_before = storage.reads();
    client
        .stream_contents(MODEL, body, &facts, &mut |_| {})
        .await
        .map_err(|error| format!("stream_contents after /login failed: {error}"))?;
    let reads_delta = storage.reads().saturating_sub(reads_before);
    if reads_delta != 1 {
        return Err(format!(
            "stream_contents made {reads_delta} store reads, expected 1"
        ));
    }
    let captured = sender
        .last_api()
        .ok_or_else(|| "stream_contents: no API call recorded".to_owned())?;
    if captured.authorization.as_deref() != Some("Bearer at-stream")
        || captured.project.as_deref() != Some("proj-stream")
    {
        return Err(format!(
            "stream_contents sent wrong auth/project: {:?} / {:?}",
            captured.authorization, captured.project
        ));
    }
    check_retry_401_project_switch(store, client, sender, fresh_expiry).await
}

async fn check_retry_401_project_switch(
    store: &SubscriptionStore,
    client: &Client,
    sender: &MockOAuthSender,
    fresh_expiry: u64,
) -> Result<(), String> {
    let retry_client = client.clone().with_retry(RetryPolicy {
        max_retries: 1,
        initial: Duration::from_millis(1),
        multiplier: 1,
        service_disabled: &[],
    });
    let replacement = make_credentials(
        "at-401-retry",
        "rt-401-retry",
        fresh_expiry.saturating_add(TOKEN_LIFETIME_SECS * 2),
        "proj-401-retry",
    );
    sender.push_api(ScriptedApiReply::UnauthorizedThenSave {
        store: store.clone(),
        replacement,
    });
    sender.push_api(ScriptedApiReply::Ok);
    retry_client
        .generate(MODEL, r#"{"contents":[]}"#)
        .await
        .map_err(|error| format!("401 retry after /login failed: {error}"))?;
    let captured = sender
        .last_api()
        .ok_or_else(|| "401 retry: no API call recorded".to_owned())?;
    if captured.authorization.as_deref() != Some("Bearer at-401-retry")
        || captured.project.as_deref() != Some("proj-401-retry")
    {
        return Err(format!(
            "401 retry sent wrong auth/project: {:?} / {:?}",
            captured.authorization, captured.project
        ));
    }
    check_web_search_model_and_short_expiry().await
}

async fn check_web_search_model_and_short_expiry() -> Result<(), String> {
    let fresh = now_secs().saturating_add(TOKEN_LIFETIME_SECS);
    let initial = make_credentials("at-ws-1", "rt-ws-1", fresh, "proj-ws-1");
    let storage = SimStorage::new(&initial);
    let store = storage.store();
    let sender = MockOAuthSender::new([ScriptedReply::TokenWithExpiry {
        access_token: "at-short".to_owned(),
        refresh_token: Some("rt-short".to_owned()),
        expires_in: SHORT_TOKEN_LIFETIME_SECS,
    }]);
    let auth = store
        .load_auth(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .await?;
    let endpoint = Endpoint::for_subscription(&auth, Some("https://gemini.test"));
    let client = Client::new(endpoint, Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .with_retry(RetryPolicy::NONE);
    sender.push_api(ScriptedApiReply::Catalog {
        web_search_model: "gemini-2.5-flash".to_owned(),
    });
    sender.push_api(ScriptedApiReply::Ok);
    client
        .generate_web_search(MODEL, r#"{"contents":[]}"#)
        .await
        .map_err(|error| format!("web search account 1 failed: {error}"))?;
    let second = make_credentials(
        "at-ws-2",
        "rt-ws-2",
        fresh.saturating_add(TOKEN_LIFETIME_SECS),
        "proj-ws-2",
    );
    store.save(&second).await?;
    sender.push_api(ScriptedApiReply::Catalog {
        web_search_model: "gemini-2.5-pro".to_owned(),
    });
    sender.push_api(ScriptedApiReply::Ok);
    client
        .generate_web_search(MODEL, r#"{"contents":[]}"#)
        .await
        .map_err(|error| format!("web search account 2 failed: {error}"))?;
    let captured = sender
        .last_api()
        .ok_or_else(|| "web search account 2: no API call recorded".to_owned())?;
    if captured.model.as_deref() != Some("gemini-2.5-pro")
        || captured.project.as_deref() != Some("proj-ws-2")
    {
        return Err(format!(
            "web search account switch used wrong model/project: {:?} / {:?}",
            captured.model, captured.project
        ));
    }
    auth.invalidate("at-ws-2");
    let short_token = auth
        .token()
        .await
        .map_err(|error| format!("short-lived token refresh failed: {error}"))?;
    if short_token != "at-short" {
        return Err(format!(
            "short-lived token refresh got {short_token:?}, expected at-short"
        ));
    }
    Ok(())
}

async fn run_notice_session(runtime: &Nanocode, session_id: &str) -> Result<bool, String> {
    let (agent, mut events) = runtime
        .spawn()
        .session_id(session_id)
        .build()
        .await
        .map_err(|error| format!("spawn {session_id}: {error}"))?;
    let handle = agent
        .prompt(PromptRequest::new("hello").request_id(format!("turn-{session_id}")))
        .await
        .map_err(|error| format!("admit {session_id}: {error}"))?;
    let mut saw_notice = false;
    let mut inspect = |event: AgentEvent| {
        if event.kind == AgentEventKind::RunError
            && let Ok(payload) = serde_json::from_str::<Value>(event.payload.get())
            && payload.get("error").and_then(Value::as_str) == Some(CONNECTION_NOTICE)
        {
            saw_notice = true;
        }
    };
    let mut result_fut = pin!(handle.result());
    let outcome = loop {
        let mut recv_fut = pin!(events.recv());
        match select(result_fut.as_mut(), recv_fut.as_mut()).await {
            Either::Left((done, _)) => break done,
            Either::Right((Some(event), _)) => inspect(event),
            Either::Right((None, _)) => break result_fut.await,
        }
    };
    while let Some(event) = events.try_recv() {
        inspect(event);
    }
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown {session_id}: {error}"))?;
    let _ = outcome.map_err(|error| format!("turn {session_id}: {error}"))?;
    Ok(saw_notice)
}

async fn check_harness_reset() -> Result<(), String> {
    let sender = MockOAuthSender::new([]);
    let endpoint = Endpoint {
        base_url: "https://gemini.test".to_owned(),
        auth: Auth::None,
        user_agent: "sim".to_owned(),
        route: Route::Antigravity {
            project: "proj-harness".to_owned(),
        },
        notice: Some(CONNECTION_NOTICE.to_owned()),
    };
    let harness = AntigravityHarness::new()
        .sender(Arc::clone(&sender) as Arc<dyn layer::Sender>)
        .endpoint(endpoint)
        .retry(RetryPolicy::NONE);
    let reset_handle = harness.clone();
    let tools = Tools::builder()
        .without_defaults()
        .build()
        .map_err(|error| error.to_string())?;
    let store = MemoryStore::new().map_err(|error| error.to_string())?;
    let runtime = Nanocode::builder(crate::context())
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir())
        .durability(store)
        .tools(tools)
        .google(harness)
        .for_backend::<super::Gemini>()
        .model(MODEL)
        .build()
        .map_err(|error| format!("harness reset build: {error}"))?;
    if !run_notice_session(&runtime, "0190f5a2-7c1e-7000-8000-0000000a6e01").await? {
        return Err("harness reset: first session did not emit fresh connection notice".to_owned());
    }
    if run_notice_session(&runtime, "0190f5a2-7c1e-7000-8000-0000000a6e02").await? {
        return Err("harness reset: cached second session emitted connection notice".to_owned());
    }
    reset_handle.reset_connection();
    if !run_notice_session(&runtime, "0190f5a2-7c1e-7000-8000-0000000a6e03").await? {
        return Err(
            "harness reset: session after reset_connection did not rebuild connection".to_owned(),
        );
    }
    Ok(())
}

async fn run(seed: u64) -> Vec<String> {
    let mut rng = Rng::derive(seed, "antigravity subscription auth");
    let mut wrong = Vec::new();
    for result in [
        check_pre_refresh_reload().await,
        check_concurrent_cas().await,
        check_cas_preserves_rotated_refresh_token().await,
        check_concurrent_rotation_invalid_grant().await,
        check_invalid_grant_race_before_peer_commit().await,
        check_transient_and_invalid_grant(&mut rng).await,
        check_cancellation().await,
        check_ready_invalidate_race().await,
        check_login_recovery().await,
        check_harness_reset().await,
    ] {
        if let Err(error) = result {
            wrong.push(error);
        }
    }
    wrong
}

pub(super) fn simulate(seed: u64) -> Vec<String> {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    match epoch(seed, &clock, "antigravity subscription auth", async {
        Ok(run(seed).await)
    }) {
        (Ended::Finished, Some(Ok(wrong))) => wrong,
        (ended, _) => vec![format!("subscription auth checks ended {ended:?}")],
    }
}
