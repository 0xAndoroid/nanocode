use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};

use nanocode::{claude, codex::auth};

use crate::{
    embedded::{Error, OpenOptions, Session},
    host::EmbedClients,
    quota::{self, ClaudeQuotaEvidence, PlanError, QuotaReport},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    OpenForkIgnored,
    ForegroundOwnerKept,
    StartWithoutHand,
    StartNamesNoHand,
    LostHandUnnamed,
    LaunchTierAfterStart,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub(crate) fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

pub async fn fetch_claude_held(
    home: &Path,
    name: &str,
    account: &str,
    organization: &str,
    http: nanocode_http::Client,
) -> Result<ClaudeQuotaEvidence, PlanError> {
    let identity = claude::subscription::ClaudeIdentity {
        account: account.to_owned(),
        organization: organization.to_owned(),
    };
    let auth = claude::claude_home_auth_held_for_sim(home, name, identity, http.clone())
        .map_err(|_| "Claude quota auth failed")?;
    quota::fetch_claude_held_with(name, auth.as_ref(), http).await
}

pub async fn fetch_codex_held(
    home: &Path,
    name: &str,
    account_id: &str,
    http: nanocode_http::Client,
) -> Result<QuotaReport, PlanError> {
    let auth = auth::load_chatgpt_home_account_held_for_sim(home, name, account_id, http.clone());
    quota::fetch_codex_quota(home, name, auth, Some(http)).await
}

pub async fn open(options: OpenOptions, clients: EmbedClients) -> Result<Session, Error> {
    Session::open_with_clients(options, clients).await
}

#[must_use]
pub fn executors(session: &Session) -> nanocode::CodeModeExecutors {
    session.executors()
}

#[must_use]
pub fn hand_connected(session: &Session) -> bool {
    session.hand_connected()
}

pub async fn open_with_source(
    options: OpenOptions,
    clients: EmbedClients,
    source: nanocode::gates::SharedGates,
) -> Result<Session, Error> {
    Session::open_with_source(options, clients, source).await
}

pub async fn stop_backend(session: &Session) -> Result<(), Error> {
    session
        .agent()
        .stop_backend()
        .await
        .map_err(|error| Error::Host(error.into()))
}
