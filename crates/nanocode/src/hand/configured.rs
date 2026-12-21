use std::{net::SocketAddr, path::Path, sync::Arc};

use crate::{NanocodeError, Tools};
use nanocode_home::SessionContext;

pub use nanocode_hand::{CommandPolicy, HandConfig, HandWorkspace, PolicyCommand};

use super::Hand;

pub fn configured_tools(
    directory: &Path,
    context: Arc<SessionContext>,
) -> Result<Tools, NanocodeError> {
    nanocode_hand::configured_tools(directory, context)
        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))
}

pub async fn listen_configured(
    address: SocketAddr,
    token: String,
    config: HandConfig,
) -> Result<(Hand, HandWorkspace), NanocodeError> {
    nanocode_hand::listen_configured(address, token, config)
        .await
        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))
}
