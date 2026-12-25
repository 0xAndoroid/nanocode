use std::path::{Path, PathBuf};

use nanocode::{
    HarnessFamily, ModelSelection, OpenAi,
    antigravity::{
        AuthMethod, GoogleConfig, PLAN_STATE_FILE, SUBSCRIPTION_STATE_FILE,
        antigravity_account_file_in, antigravity_signed_in_accounts,
    },
    claude::{
        ANTHROPIC_MESSAGES_URL, ClaudeClient, claude_home_accounts, subscription::ClaudeIdentity,
    },
    codex::{
        OpenAiAuth, OpenAiAuthError,
        auth::{
            chatgpt_account_file, chatgpt_auth_file, chatgpt_stored_account_id,
            load_chatgpt_home_account_from,
        },
    },
};

use crate::{
    config::{AuthMode, GoogleAuth, GoogleOptions},
    host::{self, EmbedClients, Result},
    identity::SlotIdentity,
    quota::{PlanError, QuotaHarness},
};

pub const OPENAI_FIRST_PARTY_BASE_URL: &str = "https://api.openai.com/v1";

const FORBIDDEN_CLAUDE_API_KEY_ENVS: [&str; 5] = [
    "ANTHROPIC_BASE_URL",
    "NANOCODE_ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "NANOCODE_ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
];

const FORBIDDEN_CODEX_API_KEY_ENVS: [&str; 5] = [
    "OPENAI_BASE_URL",
    "NANOCODE_OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "NANOCODE_MODELS_URL",
    "NANOCODE_GATEWAY",
];

#[derive(Debug, Eq, PartialEq)]
pub enum ResolvedAuth {
    Auto,
    ClaudeApiKey {
        api_key: String,
        endpoint: &'static str,
    },
    CodexApiKey {
        api_key: String,
        base_url: &'static str,
    },
    AntigravityApiKey {
        api_key: String,
    },
    ClaudePlan {
        account: Option<String>,
    },
    CodexPlan {
        account: Option<String>,
    },
    AntigravityPlan {
        method: AuthMethod,
        state: PathBuf,
    },
}

fn non_empty<'a>(env: &'a [(String, String)], name: &str) -> Option<&'a str> {
    env.iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.trim())
        .filter(|value| !value.is_empty())
}

pub(crate) fn validate_plan_route(model: &ModelSelection, direct_native: bool) -> Result<()> {
    if !direct_native {
        return Err("--auth-mode plan forbids gateways and non-native routes".into());
    }
    let family = model.family();
    if (family == HarnessFamily::Claude && model.is_openai_model())
        || (family == HarnessFamily::Codex && model.is_anthropic_model())
    {
        return Err(format!(
            "--auth-mode plan forbids cross-provider model {model} on the {family} harness"
        )
        .into());
    }
    Ok(())
}

pub fn validate_and_resolve(
    mode: AuthMode,
    model: &ModelSelection,
    direct_native: bool,
    account: Option<&str>,
    google: &GoogleOptions,
    home: &Path,
    env: &[(String, String)],
) -> Result<ResolvedAuth> {
    match mode {
        AuthMode::Auto => Ok(ResolvedAuth::Auto),
        AuthMode::ApiKey => {
            if !direct_native {
                return Err(
                    "--auth-mode api-key forbids gateways and non-native routes; use first-party endpoints only"
                        .into(),
                );
            }
            if account.is_some() {
                return Err(
                    "--account selects a subscription pool account and cannot be used with --auth-mode api-key"
                        .into(),
                );
            }
            let family = model.family();
            if family.as_str() == nanocode::pi::FAMILY {
                return Ok(ResolvedAuth::Auto);
            }
            if family == HarnessFamily::Claude {
                if model.is_openai_model() {
                    return Err(format!(
                        "--auth-mode api-key forbids cross-provider model {model} on the claude harness"
                    )
                    .into());
                }
                for name in FORBIDDEN_CLAUDE_API_KEY_ENVS {
                    if non_empty(env, name).is_some() {
                        return Err(format!(
                            "--auth-mode api-key refuses {name} to guarantee first-party Anthropic API key auth"
                        )
                        .into());
                    }
                }
                for (name, value) in env {
                    if name.starts_with("CLAUDE_CODE_USE_") && !value.trim().is_empty() {
                        return Err(format!(
                            "--auth-mode api-key refuses {name} to guarantee first-party Anthropic API key auth"
                        )
                        .into());
                    }
                }
                let api_key = non_empty(env, "ANTHROPIC_API_KEY").ok_or(
                    "--auth-mode api-key requires a non-empty ANTHROPIC_API_KEY for the claude harness",
                )?;
                nanocode_http::types::header::HeaderValue::from_str(api_key)
                    .map_err(|error| format!("ANTHROPIC_API_KEY: {error}"))?;
                return Ok(ResolvedAuth::ClaudeApiKey {
                    api_key: api_key.to_owned(),
                    endpoint: ANTHROPIC_MESSAGES_URL,
                });
            }
            if family == HarnessFamily::Codex {
                if model.is_anthropic_model() {
                    return Err(format!(
                        "--auth-mode api-key forbids cross-provider model {model} on the codex harness"
                    )
                    .into());
                }
                for name in FORBIDDEN_CODEX_API_KEY_ENVS {
                    if non_empty(env, name).is_some() {
                        return Err(format!(
                            "--auth-mode api-key refuses {name} to guarantee first-party OpenAI API key auth"
                        )
                        .into());
                    }
                }
                let api_key = non_empty(env, "OPENAI_API_KEY").ok_or(
                    "--auth-mode api-key requires a non-empty OPENAI_API_KEY for the codex harness",
                )?;
                nanocode_http::types::header::HeaderValue::from_str(api_key)
                    .map_err(|error| format!("OPENAI_API_KEY: {error}"))?;
                return Ok(ResolvedAuth::CodexApiKey {
                    api_key: api_key.to_owned(),
                    base_url: OPENAI_FIRST_PARTY_BASE_URL,
                });
            }
            if family.as_str() == nanocode::antigravity::FAMILY {
                for name in ["GEMINI_BASE_URL", "GOOGLE_GEMINI_BASE_URL"] {
                    if non_empty(env, name).is_some() {
                        return Err(format!(
                            "--auth-mode api-key refuses {name} to guarantee first-party Gemini API key auth"
                        )
                        .into());
                    }
                }
                let api_key = non_empty(env, "GEMINI_API_KEY").ok_or(
                    "--auth-mode api-key requires a non-empty GEMINI_API_KEY for the antigravity harness",
                )?;
                nanocode_http::types::header::HeaderValue::from_str(api_key)
                    .map_err(|error| format!("GEMINI_API_KEY: {error}"))?;
                return Ok(ResolvedAuth::AntigravityApiKey {
                    api_key: api_key.to_owned(),
                });
            }
            Err(format!(
                "--auth-mode api-key only allows the claude, codex, antigravity or pi harness (got {family})"
            )
            .into())
        }
        AuthMode::Plan => {
            validate_plan_route(model, direct_native)?;
            let family = model.family();
            if family == HarnessFamily::Claude {
                let accounts = claude_home_accounts(home)?;
                let signed_in = match account {
                    Some(name) => accounts.iter().any(|existing| existing == name),
                    None => !accounts.is_empty(),
                };
                if !signed_in {
                    return Err(PlanError::LoginRequired {
                        provider: QuotaHarness::Claude,
                        account: account.map(str::to_owned),
                        path: home.join("claude.json"),
                    }
                    .into());
                }
                return Ok(ResolvedAuth::ClaudePlan {
                    account: account.map(str::to_owned),
                });
            }
            if family == HarnessFamily::Codex {
                let path = match account {
                    Some(name) => chatgpt_account_file(home, name)?,
                    None => chatgpt_auth_file(home),
                };
                load_chatgpt_home_account_from(home, account).map_err(|error| -> host::Error {
                    match error {
                        OpenAiAuthError::LoginRequired(_) => PlanError::LoginRequired {
                            provider: QuotaHarness::Codex,
                            account: account.map(str::to_owned),
                            path,
                        }
                        .into(),
                        error => format!(
                            "--auth-mode plan: no ChatGPT subscription login available in {}: {error}",
                            home.display()
                        )
                        .into(),
                    }
                })?;
                return Ok(ResolvedAuth::CodexPlan {
                    account: account.map(str::to_owned),
                });
            }
            if family.as_str() == nanocode::antigravity::FAMILY {
                if let Some(name) = account {
                    if matches!(google.auth, Some(GoogleAuth::GoogleAiPlan)) {
                        return Err(
                            "--account is only supported for Antigravity subscription logins, not google-ai-plan"
                                .into(),
                        );
                    }
                    if let Some(other) = google.auth
                        && !matches!(other, GoogleAuth::Auto | GoogleAuth::Antigravity)
                    {
                        return Err(format!(
                            "--auth-mode plan forbids --google-auth {other:?}; use $NANOCODE_HOME subscription credentials only"
                        )
                        .into());
                    }
                    let state = antigravity_account_file_in(home, Some(name))?;
                    if !state.is_file() {
                        return Err(PlanError::LoginRequired {
                            provider: QuotaHarness::Antigravity,
                            account: Some(name.to_owned()),
                            path: state,
                        }
                        .into());
                    }
                    return Ok(ResolvedAuth::AntigravityPlan {
                        method: AuthMethod::Antigravity,
                        state,
                    });
                }
                let plan_path = home.join(PLAN_STATE_FILE);
                let sub_path = home.join(SUBSCRIPTION_STATE_FILE);
                let first_named_sub = || -> Option<PathBuf> {
                    let accounts = antigravity_signed_in_accounts(home).ok()?;
                    let name = accounts.into_iter().find(|name| name != "default")?;
                    antigravity_account_file_in(home, Some(&name)).ok()
                };
                let (method, state) = match google.auth {
                    Some(GoogleAuth::GoogleAiPlan) => {
                        if !plan_path.is_file() {
                            return Err(format!(
                                "--auth-mode plan: no Google AI plan login found at {}; run `nc login google-ai-plan`",
                                plan_path.display()
                            )
                            .into());
                        }
                        (AuthMethod::GoogleAiPlan, plan_path)
                    }
                    Some(GoogleAuth::Antigravity) => {
                        if sub_path.is_file() {
                            (AuthMethod::Antigravity, sub_path)
                        } else if let Some(named) = first_named_sub() {
                            (AuthMethod::Antigravity, named)
                        } else {
                            return Err(PlanError::LoginRequired {
                                provider: QuotaHarness::Antigravity,
                                account: None,
                                path: sub_path,
                            }
                            .into());
                        }
                    }
                    None | Some(GoogleAuth::Auto) => {
                        if plan_path.is_file() {
                            (AuthMethod::GoogleAiPlan, plan_path)
                        } else if sub_path.is_file() {
                            (AuthMethod::Antigravity, sub_path)
                        } else if let Some(named) = first_named_sub() {
                            (AuthMethod::Antigravity, named)
                        } else {
                            return Err(format!(
                                "--auth-mode plan: no Google subscription login found in {} (expected {} or {}); run `nc login antigravity` or `nc login google-ai-plan`",
                                home.display(),
                                SUBSCRIPTION_STATE_FILE,
                                PLAN_STATE_FILE,
                            )
                            .into());
                        }
                    }
                    Some(other) => {
                        return Err(format!(
                            "--auth-mode plan forbids --google-auth {other:?}; use $NANOCODE_HOME subscription credentials only"
                        )
                        .into());
                    }
                };
                return Ok(ResolvedAuth::AntigravityPlan { method, state });
            }
            Err(format!(
                "--auth-mode plan requires a $NANOCODE_HOME subscription login, which the {family} harness does not support"
            )
            .into())
        }
    }
}

pub fn apply(
    resolved: ResolvedAuth,
    home: &Path,
    clients: EmbedClients,
) -> Result<(EmbedClients, Option<GoogleConfig>)> {
    apply_held(resolved, None, home, clients)
}

pub fn apply_held(
    resolved: ResolvedAuth,
    identity: Option<&SlotIdentity>,
    home: &Path,
    mut clients: EmbedClients,
) -> Result<(EmbedClients, Option<GoogleConfig>)> {
    let Some(identity) = identity else {
        return apply_plain(resolved, home, clients);
    };
    match (resolved, identity) {
        (
            ResolvedAuth::ClaudePlan {
                account: Some(name),
            },
            SlotIdentity::Claude {
                account,
                organization,
            },
        ) => {
            let identity = ClaudeIdentity {
                account: account.clone(),
                organization: organization.clone(),
            };
            let client = ClaudeClient::home_subscription_held_at(home, &name, identity)
                .map_err(|error| format!("Claude subscription auth failed: {error}"))?;
            clients = clients.claude(move || client.clone());
            Ok((clients, None))
        }
        (
            ResolvedAuth::CodexPlan {
                account: Some(name),
            },
            SlotIdentity::Codex { account_id },
        ) => {
            let auth = load_chatgpt_home_account_from(home, Some(&name))?;
            let stored = chatgpt_stored_account_id(chatgpt_account_file(home, &name)?)?;
            if stored.as_ref() != Some(account_id) {
                return Err(OpenAiAuthError::AccountChanged.into());
            }
            clients = clients.openai(move || OpenAi::builder(auth.clone()));
            Ok((clients, None))
        }
        (
            ResolvedAuth::AntigravityPlan {
                method: AuthMethod::Antigravity,
                state,
            },
            SlotIdentity::Antigravity { subject },
        ) => Ok((
            clients,
            Some(GoogleConfig {
                method: Some(AuthMethod::Antigravity),
                project: None,
                location: None,
                state: Some(state),
                subject: Some(subject.clone()),
            }),
        )),
        _ => Err("the session's identity does not belong to the login this launch uses".into()),
    }
}

fn apply_plain(
    resolved: ResolvedAuth,
    home: &Path,
    mut clients: EmbedClients,
) -> Result<(EmbedClients, Option<GoogleConfig>)> {
    match resolved {
        ResolvedAuth::Auto => Ok((clients, None)),
        ResolvedAuth::ClaudeApiKey { api_key, endpoint } => {
            clients = clients.claude(move || ClaudeClient::with_api_key(endpoint, api_key.clone()));
            Ok((clients, None))
        }
        ResolvedAuth::CodexApiKey { api_key, base_url } => {
            clients = clients.openai(move || {
                OpenAi::builder(OpenAiAuth::api_key(api_key.clone())).api_base_url(base_url)
            });
            Ok((clients, None))
        }
        ResolvedAuth::AntigravityApiKey { api_key } => {
            let endpoint = nanocode::antigravity::Endpoint::from_env(|name| {
                (name == "GEMINI_API_KEY").then(|| api_key.clone())
            })
            .ok_or("could not resolve the first-party Gemini endpoint")?;
            let harness = clients.antigravity.take().unwrap_or_default();
            clients.antigravity = Some(harness.endpoint(endpoint));
            Ok((clients, None))
        }
        ResolvedAuth::ClaudePlan { account } => {
            let client = ClaudeClient::home_subscription_only_at(home, account.as_deref())
                .map_err(|error| format!("Claude subscription auth failed: {error}"))?;
            clients = clients.claude(move || client.clone());
            Ok((clients, None))
        }
        ResolvedAuth::CodexPlan { account } => {
            let auth = load_chatgpt_home_account_from(home, account.as_deref())?;
            clients = clients.openai(move || OpenAi::builder(auth.clone()));
            Ok((clients, None))
        }
        ResolvedAuth::AntigravityPlan { method, state } => Ok((
            clients,
            Some(GoogleConfig {
                method: Some(method),
                project: None,
                location: None,
                state: Some(state),
                subject: None,
            }),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nanocode::ClaudeModel;

    fn env_of(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn temp_home(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-auth-mode-{label}-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp home");
        dir
    }

    fn write_claude_home(home: &Path, keys: &[&str], secret: &str) {
        let mut entries = serde_json::Map::new();
        for key in keys {
            let payload = serde_json::json!({
                "version": 1,
                "binding": "test",
                "state": {
                    "kind": "Ready",
                    "token": {
                        "access": secret,
                        "refresh": format!("refresh-{secret}"),
                        "expires_at": 9_999_999_999_000u64,
                        "scopes": ["user:inference"]
                    },
                    "identity": {
                        "account": "acct-1",
                        "organization": "org-1"
                    }
                }
            })
            .to_string();
            entries.insert(
                (*key).to_owned(),
                serde_json::json!({"revision": 1, "payload": payload}),
            );
        }
        std::fs::write(
            home.join("claude.json"),
            serde_json::to_vec(&entries).expect("encode claude.json"),
        )
        .expect("write claude.json");
    }

    #[test]
    fn a_launch_held_to_an_identity_refuses_a_slot_signed_in_to_another() {
        let home = temp_home("held");
        std::fs::create_dir_all(home.join("chatgpt-accounts")).expect("accounts dir");
        std::fs::write(
            home.join("chatgpt-accounts/work.json"),
            serde_json::json!({"tokens": {"id_token": "e30.e30.fixture", "access_token": "fixture", "refresh_token": "fixture", "account_id": "workspace-1"}})
                .to_string(),
        )
        .expect("write login");
        let held = |identity: SlotIdentity| {
            let plan = ResolvedAuth::CodexPlan {
                account: Some("work".to_owned()),
            };
            apply_held(plan, Some(&identity), &home, EmbedClients::default()).map(|_| ())
        };
        let codex = |id: &str| SlotIdentity::Codex {
            account_id: id.to_owned(),
        };
        held(codex("workspace-1")).expect("the same account opens");
        let refused = held(codex("workspace-2")).expect_err("another account");
        assert!(matches!(
            refused.downcast_ref::<OpenAiAuthError>(),
            Some(OpenAiAuthError::AccountChanged)
        ));
        let foreign = held(SlotIdentity::Antigravity {
            subject: "subject-1".to_owned(),
        })
        .expect_err("another provider's identity");
        assert!(foreign.downcast_ref::<OpenAiAuthError>().is_none());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn api_key_mode_enforces_strict_fail_closed_zdr_rules() {
        let home = temp_home("api-key");
        let claude = ModelSelection::Claude(ClaudeModel::Sonnet46);
        let codex = HarnessFamily::Codex.default_model();
        let agy = nanocode::antigravity::AntigravityHarness::selection("gemini-4-neon");
        let pi = nanocode::pi::PiHarness::selection("claude-sonnet-4-6");
        let google = GoogleOptions::default();

        assert!(matches!(
            validate_and_resolve(
                AuthMode::ApiKey,
                &agy,
                true,
                None,
                &google,
                &home,
                &env_of(&[("GEMINI_API_KEY", "AIza-test")]),
            ),
            Ok(ResolvedAuth::AntigravityApiKey { .. })
        ));

        assert!(
            validate_and_resolve(
                AuthMode::ApiKey,
                &pi,
                true,
                None,
                &google,
                &home,
                &env_of(&[("ANTHROPIC_API_KEY", "sk-ant-test")]),
            )
            .is_ok()
        );

        assert!(
            validate_and_resolve(AuthMode::ApiKey, &claude, true, None, &google, &home, &[],)
                .is_err()
        );

        for forbidden in [
            ("ANTHROPIC_BASE_URL", "https://proxy.example.com"),
            ("ANTHROPIC_AUTH_TOKEN", "bearer-123"),
            ("CLAUDE_CODE_OAUTH_TOKEN", "oauth-123"),
            ("CLAUDE_CODE_USE_VERTEX", "1"),
            ("CLAUDE_CODE_USE_BEDROCK", "1"),
        ] {
            let res = validate_and_resolve(
                AuthMode::ApiKey,
                &claude,
                true,
                None,
                &google,
                &home,
                &env_of(&[("ANTHROPIC_API_KEY", "sk-ant-valid"), forbidden]),
            );
            assert!(res.is_err(), "expected refusal for {}", forbidden.0);
        }

        let resolved_claude = validate_and_resolve(
            AuthMode::ApiKey,
            &claude,
            true,
            None,
            &google,
            &home,
            &env_of(&[("ANTHROPIC_API_KEY", "sk-ant-valid")]),
        )
        .expect("valid claude api-key");
        assert_eq!(
            resolved_claude,
            ResolvedAuth::ClaudeApiKey {
                api_key: "sk-ant-valid".to_owned(),
                endpoint: ANTHROPIC_MESSAGES_URL,
            }
        );

        for forbidden in [
            ("OPENAI_BASE_URL", "https://proxy.example.com/v1"),
            ("NANOCODE_OPENAI_BASE_URL", "https://proxy.example.com/v1"),
            ("NANOCODE_GATEWAY", "openrouter"),
        ] {
            let res = validate_and_resolve(
                AuthMode::ApiKey,
                &codex,
                true,
                None,
                &google,
                &home,
                &env_of(&[("OPENAI_API_KEY", "sk-openai-valid"), forbidden]),
            );
            assert!(res.is_err(), "expected refusal for {}", forbidden.0);
        }

        let resolved_codex = validate_and_resolve(
            AuthMode::ApiKey,
            &codex,
            true,
            None,
            &google,
            &home,
            &env_of(&[("OPENAI_API_KEY", "sk-openai-valid")]),
        )
        .expect("valid codex api-key");
        assert_eq!(
            resolved_codex,
            ResolvedAuth::CodexApiKey {
                api_key: "sk-openai-valid".to_owned(),
                base_url: OPENAI_FIRST_PARTY_BASE_URL,
            }
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn plan_mode_uses_only_nanocode_home_subscriptions_and_never_falls_back() {
        let home = temp_home("plan");
        let claude = ModelSelection::Claude(ClaudeModel::Sonnet46);
        let codex = HarnessFamily::Codex.default_model();
        let agy = nanocode::antigravity::AntigravityHarness::selection("gemini-4-neon");
        let pi = nanocode::pi::PiHarness::selection("claude-sonnet-4-6");
        let google = GoogleOptions::default();

        let keys_env = env_of(&[
            ("ANTHROPIC_API_KEY", "sk-ant-test"),
            ("OPENAI_API_KEY", "sk-openai-test"),
            ("GEMINI_API_KEY", "AIza-test"),
        ]);

        assert!(
            validate_and_resolve(
                AuthMode::Plan,
                &claude,
                true,
                None,
                &google,
                &home,
                &keys_env,
            )
            .is_err()
        );

        assert!(
            validate_and_resolve(
                AuthMode::Plan,
                &codex,
                true,
                None,
                &google,
                &home,
                &keys_env,
            )
            .is_err()
        );

        assert!(
            validate_and_resolve(AuthMode::Plan, &agy, true, None, &google, &home, &keys_env,)
                .is_err()
        );

        assert!(
            validate_and_resolve(AuthMode::Plan, &pi, true, None, &google, &home, &keys_env,)
                .is_err()
        );

        write_claude_home(&home, &["claude", "claude/work"], "secret-token-value");
        assert_eq!(
            validate_and_resolve(
                AuthMode::Plan,
                &claude,
                true,
                Some("work"),
                &google,
                &home,
                &keys_env,
            )
            .expect("named claude account"),
            ResolvedAuth::ClaudePlan {
                account: Some("work".to_owned()),
            }
        );
        assert!(
            validate_and_resolve(
                AuthMode::Plan,
                &claude,
                true,
                Some("missing"),
                &google,
                &home,
                &keys_env,
            )
            .is_err_and(|error| matches!(
                error.downcast_ref(),
                Some(PlanError::LoginRequired {
                    provider: QuotaHarness::Claude,
                    account: Some(account),
                    ..
                }) if account == "missing"
            ))
        );

        std::fs::write(home.join(SUBSCRIPTION_STATE_FILE), b"{}").expect("write sub file");
        let resolved_agy =
            validate_and_resolve(AuthMode::Plan, &agy, true, None, &google, &home, &keys_env)
                .expect("antigravity subscription");
        assert_eq!(
            resolved_agy,
            ResolvedAuth::AntigravityPlan {
                method: AuthMethod::Antigravity,
                state: home.join(SUBSCRIPTION_STATE_FILE),
            }
        );

        let api_key_google = GoogleOptions {
            auth: Some(GoogleAuth::ApiKey),
            ..GoogleOptions::default()
        };
        assert!(
            validate_and_resolve(
                AuthMode::Plan,
                &agy,
                true,
                None,
                &api_key_google,
                &home,
                &keys_env,
            )
            .is_err()
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn antigravity_named_accounts_resolve_in_plan_and_auto_and_fail_in_api_key() {
        let home = temp_home("agy-multi");
        let agy = nanocode::antigravity::AntigravityHarness::selection("gemini-4-neon");
        let google = GoogleOptions::default();
        let accounts_dir = home.join(nanocode::antigravity::SUBSCRIPTION_ACCOUNTS_DIR);
        std::fs::create_dir_all(&accounts_dir).expect("create accounts dir");

        for name in ["gemini0", "gemini1", "gemini2", "gemini3"] {
            let creds = nanocode::antigravity::SubscriptionCredentials {
                access_token: format!("ya29.{name}"),
                refresh_token: format!("1//refresh-{name}"),
                expires_at: 9_999_999_999,
                project: format!("proj-{name}"),
                subject: None,
            };
            std::fs::write(
                accounts_dir.join(format!("{name}.json")),
                serde_json::to_vec(&creds).unwrap(),
            )
            .unwrap();
        }

        let resolved_plan = validate_and_resolve(
            AuthMode::Plan,
            &agy,
            true,
            Some("gemini2"),
            &google,
            &home,
            &[],
        )
        .expect("gemini2 in plan mode");
        assert_eq!(
            resolved_plan,
            ResolvedAuth::AntigravityPlan {
                method: AuthMethod::Antigravity,
                state: accounts_dir.join("gemini2.json"),
            }
        );

        assert!(
            validate_and_resolve(
                AuthMode::Plan,
                &agy,
                true,
                Some("gemini9"),
                &google,
                &home,
                &[],
            )
            .is_err()
        );

        assert!(
            validate_and_resolve(
                AuthMode::ApiKey,
                &agy,
                true,
                Some("gemini0"),
                &google,
                &home,
                &env_of(&[("GEMINI_API_KEY", "AIza-test")]),
            )
            .is_err()
        );

        let _ = std::fs::remove_dir_all(&home);
    }
}
