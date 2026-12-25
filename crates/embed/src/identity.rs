use std::path::Path;

use nanocode::{
    antigravity::antigravity_account_subject,
    claude::claude_home_identity,
    codex::auth::{chatgpt_account_file, chatgpt_stored_account_id},
};

use crate::{host::Result, quota::QuotaHarness};

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "provider", rename_all = "lowercase")]
pub enum SlotIdentity {
    Claude {
        account: String,
        organization: String,
    },
    Codex {
        account_id: String,
    },
    Antigravity {
        subject: String,
    },
}

pub async fn slot_identity(
    home: &Path,
    provider: QuotaHarness,
    slot: &str,
) -> Result<Option<SlotIdentity>> {
    let (home, slot) = (home.to_owned(), slot.to_owned());
    nanocode_platform::spawn_blocking(move || read(&home, provider, &slot)).await?
}

fn read(home: &Path, provider: QuotaHarness, slot: &str) -> Result<Option<SlotIdentity>> {
    Ok(match provider {
        QuotaHarness::Claude => {
            claude_home_identity(home, slot)?.map(|identity| SlotIdentity::Claude {
                account: identity.account,
                organization: identity.organization,
            })
        }
        QuotaHarness::Codex => chatgpt_stored_account_id(chatgpt_account_file(home, slot)?)?
            .map(|account_id| SlotIdentity::Codex { account_id }),
        QuotaHarness::Antigravity => antigravity_account_subject(home, Some(slot))?
            .map(|subject| SlotIdentity::Antigravity { subject }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn scratch() -> std::path::PathBuf {
        let home = std::env::temp_dir().join(format!("identity-{}", nanocode_platform::uuid_v4()));
        std::fs::create_dir_all(home.join("chatgpt-accounts")).unwrap();
        std::fs::create_dir_all(home.join("antigravity-accounts")).unwrap();
        home
    }

    fn named(home: &Path, provider: QuotaHarness, slot: &str) -> Option<SlotIdentity> {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(slot_identity(home, provider, slot))
            .unwrap()
    }

    fn claude_token() -> Value {
        json!({"access": "secret-access", "refresh": "secret-refresh", "expires_at": 1, "scopes": []})
    }

    fn save_claude(home: &Path, states: &[(&str, Value)]) {
        let entries = states
            .iter()
            .map(|(slot, state)| {
                let payload = json!({"version": 1, "binding": "binding", "state": state});
                let entry = json!({"revision": 1, "payload": payload.to_string()});
                (format!("claude/{slot}"), entry)
            })
            .collect::<serde_json::Map<_, _>>();
        std::fs::write(home.join("claude.json"), Value::Object(entries).to_string()).unwrap();
    }

    #[test]
    fn a_claude_slot_names_its_account_and_organization() {
        let home = scratch();
        assert_eq!(named(&home, QuotaHarness::Claude, "signed"), None);
        let identity = json!({"account": "account-1", "organization": "org-1"});
        save_claude(
            &home,
            &[
                (
                    "signed",
                    json!({"kind": "Ready", "token": claude_token(), "identity": identity}),
                ),
                (
                    "pending",
                    json!({"kind": "Pending", "verifier": "v", "state": "s", "redirect": "r", "expires_at": 1}),
                ),
                (
                    "exchanging",
                    json!({"kind": "Validating", "token": claude_token(), "prior": null}),
                ),
                ("out", json!({"kind": "SignedOut"})),
            ],
        );
        let signed = named(&home, QuotaHarness::Claude, "signed");
        assert_eq!(
            signed,
            Some(SlotIdentity::Claude {
                account: "account-1".into(),
                organization: "org-1".into(),
            })
        );
        assert!(!format!("{signed:?}").contains("secret"));
        for slot in ["pending", "exchanging", "out", "absent"] {
            assert_eq!(named(&home, QuotaHarness::Claude, slot), None, "{slot}");
        }
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_chatgpt_slot_names_its_account_id() {
        let home = scratch();
        let save = |slot: &str, document: Value| {
            let path = home.join("chatgpt-accounts").join(format!("{slot}.json"));
            std::fs::write(path, document.to_string()).unwrap();
        };
        save(
            "signed",
            json!({"tokens": {"id_token": "e30.e30.fixture", "access_token": "secret-access", "refresh_token": "secret-refresh", "account_id": "workspace-1"}}),
        );
        save("unfinished", json!({}));
        assert_eq!(
            named(&home, QuotaHarness::Codex, "signed"),
            Some(SlotIdentity::Codex {
                account_id: "workspace-1".into(),
            })
        );
        for slot in ["unfinished", "absent"] {
            assert_eq!(named(&home, QuotaHarness::Codex, slot), None, "{slot}");
        }
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_google_slot_names_its_subject_and_never_its_project() {
        let home = scratch();
        let save = |slot: &str, access: &str, subject: Option<&str>| {
            let mut login = json!({"access_token": access, "refresh_token": "secret-refresh", "expires_at": 1, "project": "project-1"});
            if let Some(subject) = subject {
                login["subject"] = subject.into();
            }
            let path = home
                .join("antigravity-accounts")
                .join(format!("{slot}.json"));
            std::fs::write(path, login.to_string()).unwrap();
        };
        save("signed", "secret-access", Some("subject-1"));
        save("older", "secret-access", None);
        save("unfinished", "", Some("subject-1"));
        assert_eq!(
            named(&home, QuotaHarness::Antigravity, "signed"),
            Some(SlotIdentity::Antigravity {
                subject: "subject-1".into(),
            })
        );
        for slot in ["older", "unfinished", "absent"] {
            assert_eq!(
                named(&home, QuotaHarness::Antigravity, slot),
                None,
                "{slot}"
            );
        }
        std::fs::remove_dir_all(home).unwrap();
    }
}
