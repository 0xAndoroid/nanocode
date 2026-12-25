use crate::{
    embedded::{Error, OpenOptions, Session},
    host::EmbedClients,
};

pub async fn open(options: OpenOptions, clients: EmbedClients) -> Result<Session, Error> {
    Session::open_with_clients(options, clients).await
}

#[must_use]
pub fn hand_connected(session: &Session) -> bool {
    session.hand_connected()
}
