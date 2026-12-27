use super::model_max_tokens;
use super::{ContentBlock, Message, MessagesRequest, Result, Role, State, StopReason};
use crate::{OutputConfig, collect_stream};
use nanocode_agent_core::{ModelSelection, NanocodeError, title};
use nanocode_sync::StreamExt;
use serde_json::json;
use std::sync::Arc;

impl State {
    pub(super) async fn generate_title(
        &self,
        content: String,
        model: ModelSelection,
    ) -> Result<Option<String>> {
        let Some(input) = title::input(&content) else {
            return Ok(None);
        };
        let mut request = MessagesRequest {
            max_tokens: model_max_tokens(&model.model)
                .or(self.max_tokens)
                .ok_or_else(|| {
                    NanocodeError::InvalidRequest(format!(
                        "unknown output limit for the title model {}",
                        model.model
                    ))
                })?,
            model: model.model,
            cache_control: None,
            output_config: Some(OutputConfig {
                effort: None,
                format: Some(json!({
                    "type": "json_schema",
                    "schema": title::schema(),
                })),
            }),
            effort_updates: false,
            speed: None,
            tool_choice: None,
            thinking: Some(json!({"type": "disabled"})),
            context_management: None,
            compaction: None,
            diagnostics: None,
            system: Some(Arc::new(title::INSTRUCTIONS.into())),
            messages: vec![Message::text(Role::User, input)],
            container: None,
            tools: Vec::new(),
        };
        self.client.prepare_request(&mut request);
        let failed = |stage: &str| super::provider_error(format!("session title {stage} failed"));
        let mut stream = self
            .client
            .stream(&request)
            .await
            .map_err(super::provider_error)?;
        let first = stream
            .next()
            .await
            .ok_or_else(|| failed("stream"))?
            .map_err(super::provider_error)?;
        let response = collect_stream(first, stream)
            .await
            .map_err(super::provider_error)?;
        super::spend_aside(&self.session_id, &request.model, &response.usage);
        if response.stop_reason != Some(StopReason::EndTurn) {
            return Err(failed("response"));
        }
        let text: String = response
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        Ok(title::parse(&text))
    }
}
