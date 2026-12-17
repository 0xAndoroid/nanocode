use std::path::{Path, PathBuf};

use nanocode::{
    HarnessFamily, ModelSelection, OpenAi,
    antigravity::{
        AuthMethod, GoogleConfig, PLAN_STATE_FILE, SUBSCRIPTION_STATE_FILE,
        antigravity_account_file_in, antigravity_signed_in_accounts,
    },
    claude::{ANTHROPIC_MESSAGES_URL, ClaudeClient, claude_home_accounts},
    codex::OpenAiAuth,
};

use crate::{
    cli::{AuthModeArg, GoogleArgs, GoogleAuthArg},
    host::{ModelClients, Result},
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
    mode: AuthModeArg,
    model: &ModelSelection,
    direct_native: bool,
    account: Option<&str>,
    google: &GoogleArgs,
    home: &Path,
    env: &[(String, String)],
) -> Result<ResolvedAuth> {
    match mode {
        AuthModeArg::Auto => {
            if let Some(name) = account {
                let family = model.family();
                if family == HarnessFamily::Claude {
                    let accounts = claude_home_accounts(home)?;
                    if !accounts.iter().any(|existing| existing == name) {
                        return Err(format!(
                            "Claude account {name:?} is not signed in at {}; run `nc login claude --account {name}`",
                            home.join("claude.json").display()
                        )
                        .into());
                    }
                    return Ok(ResolvedAuth::ClaudePlan {
                        account: Some(name.to_owned()),
                    });
                }
                if family == HarnessFamily::Codex {
                    nanocode::codex::auth::load_chatgpt_home_account_from(home, Some(name))?;
                    return Ok(ResolvedAuth::CodexPlan {
                        account: Some(name.to_owned()),
                    });
                }
                if family.as_str() == nanocode::antigravity::FAMILY {
                    let state = antigravity_account_file_in(home, Some(name))?;
                    if !state.is_file() {
                        return Err(format!(
                            "Antigravity account {name:?} is not signed in at {}; run `nc login antigravity --account {name}`",
                            state.display()
                        )
                        .into());
                    }
                    return Ok(ResolvedAuth::AntigravityPlan {
                        method: AuthMethod::Antigravity,
                        state,
                    });
                }
                return Err(format!(
                    "--account is only supported for the claude, codex, and antigravity harnesses (got {family})"
                )
                .into());
            }
            Ok(ResolvedAuth::Auto)
        }
        AuthModeArg::ApiKey => {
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
        AuthModeArg::Plan => {
            validate_plan_route(model, direct_native)?;
            let family = model.family();
            if family == HarnessFamily::Claude {
                let accounts = claude_home_accounts(home)?;
                match account {
                    Some(name) => {
                        if !accounts.iter().any(|existing| existing == name) {
                            return Err(format!(
                                "--auth-mode plan: Claude account {name:?} is not signed in at {}; run `nc login claude --account {name}`",
                                home.join("claude.json").display()
                            )
                            .into());
                        }
                    }
                    None => {
                        if accounts.is_empty() {
                            return Err(format!(
                                "--auth-mode plan: no Claude subscription login found in {}; run `nc login claude`",
                                home.join("claude.json").display()
                            )
                            .into());
                        }
                    }
                }
                return Ok(ResolvedAuth::ClaudePlan {
                    account: account.map(str::to_owned),
                });
            }
            if family == HarnessFamily::Codex {
                nanocode::codex::auth::load_chatgpt_home_account_from(home, account).map_err(
                    |error| {
                        format!(
                            "--auth-mode plan: no ChatGPT subscription login available in {}: {error}",
                            home.display()
                        )
                    },
                )?;
                return Ok(ResolvedAuth::CodexPlan {
                    account: account.map(str::to_owned),
                });
            }
            if family.as_str() == nanocode::antigravity::FAMILY {
                if let Some(name) = account {
                    if matches!(google.auth, Some(GoogleAuthArg::GoogleAiPlan)) {
                        return Err(
                            "--account is only supported for Antigravity subscription logins, not google-ai-plan"
                                .into(),
                        );
                    }
                    if let Some(other) = google.auth
                        && !matches!(other, GoogleAuthArg::Auto | GoogleAuthArg::Antigravity)
                    {
                        return Err(format!(
                            "--auth-mode plan forbids --google-auth {other:?}; use $NANOCODE_HOME subscription credentials only"
                        )
                        .into());
                    }
                    let state = antigravity_account_file_in(home, Some(name))?;
                    if !state.is_file() {
                        return Err(format!(
                            "--auth-mode plan: Antigravity account {name:?} is not signed in at {}; run `nc login antigravity --account {name}`",
                            state.display()
                        )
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
                    Some(GoogleAuthArg::GoogleAiPlan) => {
                        if !plan_path.is_file() {
                            return Err(format!(
                                "--auth-mode plan: no Google AI plan login found at {}; run `nc login google-ai-plan`",
                                plan_path.display()
                            )
                            .into());
                        }
                        (AuthMethod::GoogleAiPlan, plan_path)
                    }
                    Some(GoogleAuthArg::Antigravity) => {
                        if sub_path.is_file() {
                            (AuthMethod::Antigravity, sub_path)
                        } else if let Some(named) = first_named_sub() {
                            (AuthMethod::Antigravity, named)
                        } else {
                            return Err(format!(
                                "--auth-mode plan: no Antigravity subscription login found at {}; run `nc login antigravity`",
                                sub_path.display()
                            )
                            .into());
                        }
                    }
                    None | Some(GoogleAuthArg::Auto) => {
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
    mut clients: ModelClients,
) -> Result<(ModelClients, Option<GoogleConfig>)> {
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
            let auth =
                nanocode::codex::auth::load_chatgpt_home_account_from(home, account.as_deref())?;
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
    fn api_key_mode_enforces_strict_fail_closed_zdr_rules() {
        let home = temp_home("api-key");
        let claude = ModelSelection::Claude(ClaudeModel::Sonnet46);
        let codex = HarnessFamily::Codex.default_model();
        let agy = nanocode::antigravity::AntigravityHarness::selection("gemini-4-neon");
        let pi = nanocode::pi::PiHarness::selection("claude-sonnet-4-6");
        let google = GoogleArgs::default();

        assert!(matches!(
            validate_and_resolve(
                AuthModeArg::ApiKey,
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
                AuthModeArg::ApiKey,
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
            validate_and_resolve(
                AuthModeArg::ApiKey,
                &claude,
                true,
                None,
                &google,
                &home,
                &[],
            )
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
                AuthModeArg::ApiKey,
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
            AuthModeArg::ApiKey,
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
                AuthModeArg::ApiKey,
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
            AuthModeArg::ApiKey,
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
        let google = GoogleArgs::default();

        let keys_env = env_of(&[
            ("ANTHROPIC_API_KEY", "sk-ant-test"),
            ("OPENAI_API_KEY", "sk-openai-test"),
            ("GEMINI_API_KEY", "AIza-test"),
        ]);

        assert!(
            validate_and_resolve(
                AuthModeArg::Plan,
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
                AuthModeArg::Plan,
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
            validate_and_resolve(
                AuthModeArg::Plan,
                &agy,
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
                AuthModeArg::Plan,
                &pi,
                true,
                None,
                &google,
                &home,
                &keys_env,
            )
            .is_err()
        );

        write_claude_home(&home, &["claude", "claude/work"], "secret-token-value");
        assert_eq!(
            validate_and_resolve(
                AuthModeArg::Plan,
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
                AuthModeArg::Plan,
                &claude,
                true,
                Some("missing"),
                &google,
                &home,
                &keys_env,
            )
            .is_err()
        );

        std::fs::write(home.join(SUBSCRIPTION_STATE_FILE), b"{}").expect("write sub file");
        let resolved_agy = validate_and_resolve(
            AuthModeArg::Plan,
            &agy,
            true,
            None,
            &google,
            &home,
            &keys_env,
        )
        .expect("antigravity subscription");
        assert_eq!(
            resolved_agy,
            ResolvedAuth::AntigravityPlan {
                method: AuthMethod::Antigravity,
                state: home.join(SUBSCRIPTION_STATE_FILE),
            }
        );

        let api_key_google = GoogleArgs {
            auth: Some(GoogleAuthArg::ApiKey),
            ..GoogleArgs::default()
        };
        assert!(
            validate_and_resolve(
                AuthModeArg::Plan,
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
        let google = GoogleArgs::default();
        let accounts_dir = home.join(nanocode::antigravity::SUBSCRIPTION_ACCOUNTS_DIR);
        std::fs::create_dir_all(&accounts_dir).expect("create accounts dir");

        for name in ["gemini0", "gemini1", "gemini2", "gemini3"] {
            let creds = nanocode::antigravity::SubscriptionCredentials {
                access_token: format!("ya29.{name}"),
                refresh_token: format!("1//refresh-{name}"),
                expires_at: 9_999_999_999,
                project: format!("proj-{name}"),
            };
            std::fs::write(
                accounts_dir.join(format!("{name}.json")),
                serde_json::to_vec(&creds).unwrap(),
            )
            .unwrap();
        }

        let resolved_plan = validate_and_resolve(
            AuthModeArg::Plan,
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

        let resolved_auto = validate_and_resolve(
            AuthModeArg::Auto,
            &agy,
            true,
            Some("gemini0"),
            &google,
            &home,
            &[],
        )
        .expect("gemini0 in auto mode");
        assert_eq!(
            resolved_auto,
            ResolvedAuth::AntigravityPlan {
                method: AuthMethod::Antigravity,
                state: accounts_dir.join("gemini0.json"),
            }
        );

        assert!(
            validate_and_resolve(
                AuthModeArg::Plan,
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
                AuthModeArg::ApiKey,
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

    #[test]
    fn strict_hosts_reject_unconfigured_families_and_pin_child_admission() {
        use crate::{
            cli::{HarnessArg, SessionArgs},
            host::Host,
        };
        let home = temp_home("strict-host");
        write_claude_home(&home, &["claude/work"], "fixture");
        crate::prepare::choose_test_shell();
        let rt = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let args = SessionArgs {
                home: Some(home.clone()),
                workspace: Some(home.clone()),
                ephemeral: true,
                account: Some("work".into()),
                harness: Some(HarnessArg::Claude),
                auth_mode: Some(AuthModeArg::Plan),
                model: Some("claude-sonnet-4-6".into()),
                ..SessionArgs::default()
            };
            let mut prepared =
                crate::prepare(&args, ModelClients::default(), &mut |_| Ok(()), true)
                    .await
                    .unwrap();
            for mode in [AuthModeArg::Plan, AuthModeArg::ApiKey] {
                if mode == AuthModeArg::ApiKey {
                    let mut config = prepared.host.config.clone();
                    config.auth_mode = mode;
                    (config.clients, config.google_override) = apply(
                        ResolvedAuth::ClaudeApiKey {
                            api_key: "fixture".into(),
                            endpoint: ANTHROPIC_MESSAGES_URL,
                        },
                        &home,
                        ModelClients::default(),
                    )
                    .unwrap();
                    prepared.host = Host::build(config, &prepared.model, prepared.thinking)
                        .await
                        .unwrap();
                }
                let runtime = &prepared.host.runtime;
                let policy = runtime.subagents().unwrap().spawn_policy();
                assert!(policy.admit_model(&prepared.model).is_ok());
                let (parent, _) = runtime
                    .spawn()
                    .harness_model(prepared.model.clone())
                    .build()
                    .await
                    .unwrap();
                let (child, _) = parent.spawn().await.unwrap();
                let (grandchild, _) = child.spawn().await.unwrap();
                assert_eq!(grandchild.settings().await.unwrap().0, prepared.model);
                for other in [
                    HarnessFamily::Codex.default_model(),
                    nanocode::pi::PiHarness::selection("gpt-5.4"),
                    HarnessFamily::new(nanocode::antigravity::FAMILY).default_model(),
                ] {
                    assert!(
                        runtime
                            .spawn()
                            .harness_model(other.clone())
                            .build()
                            .await
                            .is_err(),
                        "{mode:?}: {other}"
                    );
                    assert!(policy.admit_model(&other).is_err(), "{mode:?}: {other}");
                    let options = nanocode::agent::SpawnOptions::new().harness_model(other.clone());
                    assert!(
                        grandchild.spawn_with(options).await.is_err(),
                        "{mode:?}: {other}"
                    );
                }
                runtime.shutdown().await.unwrap();
            }
        });
        std::fs::remove_dir_all(home).unwrap();
    }
}
