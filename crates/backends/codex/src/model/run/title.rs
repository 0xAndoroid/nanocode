use super::*;
use crate::client::responses::StrictJsonSchema;
use nanocode_agent_core::title;

pub(crate) async fn generate_title(
    mut config: ModelConfig,
    connect: impl FnOnce(Arc<ModelConfig>) -> ResponsesClientBox,
    provider_session_id: &str,
    model: Model,
    thinking: Thinking,
    content: &str,
) -> Result<Option<String>> {
    let Some(input) = title::input(content) else {
        return Ok(None);
    };
    let thinking = if crate::sim::mutated(crate::sim::Mutation::TitleThinkingIgnored) {
        model.default_thinking()
    } else {
        thinking
    };
    config.retarget(model);
    config.strict_json_schema = Some(StrictJsonSchema::new("session_title", title::schema()));
    let (events, _events) = EventSink::channel(provider_session_id.to_owned());
    let factory = ResponsesAttemptFactory::new(
        request_profile(
            provider_session_id,
            provider_session_id,
            Vec::new(),
            title::INSTRUCTIONS,
            model,
            false,
            false,
        )?,
        events,
        Arc::new(TransportStats::default()),
    );
    let history = ManagedSessionState::new(vec![ResponseItem::message(
        MessageRole::User,
        [ContentItem::InputText {
            text: input.into_boxed_str(),
        }],
    )])
    .generation_request();
    let ResponsesOutput::Generation(response) = connect(Arc::new(config))
        .execute(factory.generation(1, &history, model, thinking, ServiceTier::Standard))
        .await?
        .into_output()
    else {
        return Err(NanocodeError::InvalidAttemptState {
            detail: "a session title returned a non-generation response",
        });
    };
    Ok(response.final_message.as_deref().and_then(title::parse))
}
