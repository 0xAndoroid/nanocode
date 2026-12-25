use std::sync::atomic::{AtomicU8, Ordering};

use crate::{
    embedded::{Error, OpenOptions, Session},
    host::EmbedClients,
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
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub(crate) fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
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

pub async fn stop_backend(session: &Session) -> Result<(), Error> {
    session
        .agent()
        .stop_backend()
        .await
        .map_err(|error| Error::Host(error.into()))
}
