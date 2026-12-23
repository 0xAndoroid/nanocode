use serde::{Deserialize, Serialize};

pub const MAX_SESSIONS: usize = 64;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum ForegroundKind {
    Command,
    Cell,
    Nested,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ForegroundReceipt {
    pub session_id: String,
    pub turn_id: Option<String>,
    pub call_id: String,
    pub launch_id: String,
    pub kind: ForegroundKind,
    pub exit_code: Option<i32>,
    pub success: bool,
    pub output: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum ForegroundAction {
    Open,
    Verify,
    Drain,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ForegroundProof {
    pub session_id: String,
    pub incarnation: String,
    pub action: ForegroundAction,
    pub receipts: Vec<ForegroundReceipt>,
}

#[cfg(not(target_family = "wasm"))]
mod native;
#[cfg(not(target_family = "wasm"))]
pub use native::{Admission, Foreground, ForegroundHandle, Ticket, Unknown};
