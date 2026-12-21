use crate::client::responses::ResponseItem;
use nanocode_backend_codex_tools::web_search::SearchCommands;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Serialize)]
pub(crate) struct SearchRequest<'a> {
    pub(crate) id: &'a str,
    pub(crate) model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) input: Option<&'a [ResponseItem]>,
    pub(crate) commands: &'a SearchCommands,
    pub(crate) settings: SearchSettings,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) max_output_tokens: Option<u64>,
}

#[derive(Serialize)]
pub(crate) struct SearchSettings {
    pub(crate) allowed_callers: [&'static str; 1],
    pub(crate) external_web_access: bool,
}

#[derive(Deserialize)]
pub(crate) struct SearchResponse {
    #[serde(default, rename = "encrypted_output")]
    pub(crate) _encrypted_output: Option<String>,
    pub(crate) output: String,
    #[serde(default)]
    pub(crate) results: Option<Vec<Value>>,
}
