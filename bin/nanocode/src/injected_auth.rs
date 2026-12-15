use std::sync::{Arc, RwLock};

use nanocode::{
    OpenAi,
    antigravity::{AntigravityHarness, Client, Endpoint, SubscriptionAuth},
    claude::{
        ClaudeAuthFuture, ClaudeAuthProvider, ClaudeAuthUnavailable, ClaudeClient, subscription,
    },
    codex::{
        OpenAiAuth, OpenAiAuthError, OpenAiAuthMode, OpenAiAuthSnapshot,
        auth::{OpenAiAuthFuture, OpenAiAuthSource},
    },
};
use nanocode_http::header::{HeaderMap, HeaderValue};
use serde::Deserialize;

use crate::{cli::HarnessArg, host::ModelClients};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct InjectedAuthState {
    access_token: String,
    expires_at: u64,
    account_id: Option<String>,
    project_id: Option<String>,
    #[serde(skip)]
    revision: u64,
}

#[derive(Clone)]
pub(crate) struct InjectedAuth {
    harness: HarnessArg,
    state: Arc<RwLock<InjectedAuthState>>,
}

impl InjectedAuthState {
    fn check_expiry(&self) -> Result<(), &'static str> {
        if self.expires_at <= nanocode_platform::unix_millis() / 1000 {
            return Err("injected access token expired; call session.update_auth_token");
        }
        Ok(())
    }

    fn validate(&self, harness: HarnessArg) -> Result<(), &'static str> {
        if self.access_token.is_empty()
            || !self
                .access_token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-._~+/=".contains(&b))
        {
            return Err("injected_auth requires a non-empty OAuth access_token");
        }
        self.check_expiry()?;
        match harness {
            HarnessArg::Pi => return Err("pi does not support injected_auth"),
            HarnessArg::Codex => {
                let id = self
                    .account_id
                    .as_deref()
                    .ok_or("Codex requires account_id")?;
                if id.trim().is_empty() || HeaderValue::from_str(id).is_err() {
                    return Err("invalid Codex account_id");
                }
            }
            HarnessArg::Claude => {
                subscription::token_headers(&self.access_token)
                    .map_err(|_| "invalid Claude access_token")?;
            }
            HarnessArg::Antigravity => {}
        }
        Ok(())
    }
}

impl InjectedAuth {
    pub(crate) fn new(harness: HarnessArg, state: InjectedAuthState) -> Result<Self, &'static str> {
        state.validate(harness)?;
        nanocode_process::register_output_secret(&state.access_token);
        Ok(Self {
            harness,
            state: Arc::new(RwLock::new(state)),
        })
    }

    pub(crate) fn update(&self, mut state: InjectedAuthState) -> Result<(), &'static str> {
        state.validate(self.harness)?;
        nanocode_process::register_output_secret(&state.access_token);
        let mut current = self
            .state
            .write()
            .map_err(|_| "injected auth unavailable")?;
        state.revision = current.revision.wrapping_add(1);
        *current = state;
        Ok(())
    }

    fn read<T>(&self, f: impl FnOnce(&InjectedAuthState) -> T) -> Result<T, &'static str> {
        let state = self.state.read().map_err(|_| "injected auth unavailable")?;
        state.check_expiry()?;
        Ok(f(&state))
    }

    pub(crate) fn apply(
        self,
        mut clients: ModelClients,
        account: Option<&str>,
    ) -> crate::host::Result<ModelClients> {
        match self.harness {
            HarnessArg::Claude => {
                let client =
                    ClaudeClient::subscription(ClaudeClient::http_client(), Arc::new(self))
                        .with_account(crate::quota::account_label(account));
                Ok(clients.claude(move || client.clone()))
            }
            HarnessArg::Codex => {
                let auth = OpenAiAuth::managed_chatgpt(Arc::new(self));
                Ok(clients.openai(move || OpenAi::builder(auth.clone())))
            }
            HarnessArg::Antigravity => {
                let sender = Client::native_sender()?;
                let project = self.read(|state| state.project_id.clone().unwrap_or_default())?;
                let auth = SubscriptionAuth::injected(project, Arc::clone(&sender), move || {
                    self.read(|state| {
                        (
                            state.access_token.clone(),
                            state.project_id.clone().unwrap_or_default(),
                        )
                    })
                    .map_err(str::to_owned)
                });
                clients.antigravity = Some(
                    AntigravityHarness::new()
                        .endpoint(Endpoint::for_subscription(&auth, None))
                        .sender(sender),
                );
                Ok(clients)
            }
            HarnessArg::Pi => Err("pi does not support injected_auth".into()),
        }
    }
}

impl ClaudeAuthProvider for InjectedAuth {
    fn headers(&self) -> ClaudeAuthFuture<'_, Result<HeaderMap, ClaudeAuthUnavailable>> {
        Box::pin(async {
            self.read(|state| subscription::token_headers(&state.access_token))
                .map_err(ClaudeAuthUnavailable::new)?
                .map_err(|error| ClaudeAuthUnavailable::new(error.to_string()))
        })
    }

    fn recover_unauthorized<'a>(
        &'a self,
        _: &'a HeaderMap,
    ) -> ClaudeAuthFuture<'a, Result<bool, ClaudeAuthUnavailable>> {
        Box::pin(async {
            Err(ClaudeAuthUnavailable::new(
                "Claude rejected the injected access token (HTTP 401); call session.update_auth_token",
            ))
        })
    }
}

impl OpenAiAuthSource for InjectedAuth {
    fn validate(&self) -> Result<(), OpenAiAuthError> {
        self.read(|_| ())
            .map_err(|error| OpenAiAuthError::Unavailable(error.into()))
    }

    fn snapshot(&self) -> OpenAiAuthFuture<'_, Result<OpenAiAuthSnapshot, OpenAiAuthError>> {
        Box::pin(async {
            self.read(|state| {
                OpenAiAuthSnapshot::new(
                    OpenAiAuthMode::ChatGpt,
                    state.access_token.as_str(),
                    state.account_id.as_deref(),
                    false,
                    state.revision,
                )
            })
            .map_err(|error| OpenAiAuthError::Unavailable(error.into()))
        })
    }

    fn is_current(&self, snapshot: &OpenAiAuthSnapshot) -> bool {
        self.read(|state| snapshot.revision() == state.revision)
            .unwrap_or(false)
    }

    fn recover_unauthorized(
        &self,
        _: &OpenAiAuthSnapshot,
    ) -> OpenAiAuthFuture<'_, Result<(), OpenAiAuthError>> {
        Box::pin(async {
            Err(OpenAiAuthError::Unavailable(
                "Codex rejected the injected access token (HTTP 401); call session.update_auth_token".into(),
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn state(token: &str, id: &str) -> InjectedAuthState {
        serde_json::from_value(json!({
            "access_token": token, "expires_at": nanocode_platform::unix_millis()/1000 + 3600,
            "account_id": id
        }))
        .unwrap()
    }

    #[test]
    fn rejected_rotation_preserves_the_last_snapshot_across_client_clones() {
        let auth =
            InjectedAuth::new(HarnessArg::Codex, state("initial-test-token", "old")).unwrap();
        let child = auth.clone();
        nanocode_platform::block_on(async {
            let before = child.snapshot().await.unwrap();
            assert!(auth.update(state("bad-test-token", "bad\nheader")).is_err());
            assert!(child.is_current(&before));
            assert_eq!(child.snapshot().await.unwrap().bearer(), before.bearer());
            auth.update(state("next-test-token", "new")).unwrap();
            assert!(!child.is_current(&before));
            let after = child.snapshot().await.unwrap();
            assert_eq!(after.bearer(), "next-test-token");
            assert_eq!(after.account_id(), Some("new"));
            assert!(auth.is_current(&after));
        });
    }

    #[test]
    fn claude_authorization_is_sensitive_and_retired_tokens_stay_redacted() {
        let auth = InjectedAuth::new(HarnessArg::Claude, state("test-claude-one", "acct")).unwrap();
        let child = auth.clone();
        auth.update(state("test-claude-two", "acct")).unwrap();
        let headers = nanocode_platform::block_on(child.headers()).unwrap();
        assert!(headers["authorization"].is_sensitive());
        assert_eq!(headers["authorization"], "Bearer test-claude-two");
        assert_eq!(
            nanocode_process::redact_output("test-claude-one test-claude-two".into()),
            "[REDACTED] [REDACTED]"
        );
    }
}
