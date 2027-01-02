use crate::sim::{Mutation, mutated};
use nanocode_backend_grok_client::{Client, GrokToolSpec, VideoGenerationRequest};
use nanocode_backend_grok_tools::{
    Engine, MEDIA_NAMES, MediaClient, MediaFuture, MediaImage, MediaVideoRequest, NAMES,
    ToolRunOutput, description, parameters,
};
use nanocode_process_contracts::{FileHost, SessionEnvironment, ShellExecutor};
use nanocode_tool_contracts::{
    Tool, ToolCallFuture, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolOutputContent,
    ToolResult,
};
use nanocode_tool_host::{Tools, ToolsBuildError};
use nanocode_types::ImageDetail;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;

pub const HAND_TOOLS: [&str; 6] = NAMES;
pub const MEDIA_TOOLS: [&str; 4] = MEDIA_NAMES;

#[derive(Clone)]
pub struct ClientMedia {
    client: Client,
    session_id: String,
}

impl ClientMedia {
    #[must_use]
    pub const fn new(client: Client, session_id: String) -> Self {
        Self { client, session_id }
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }
}

impl MediaClient for ClientMedia {
    fn generate_image<'a>(
        &'a self,
        prompt: &'a str,
        aspect_ratio: &'a str,
    ) -> MediaFuture<'a, Result<MediaImage, String>> {
        Box::pin(async move {
            let generated = self
                .client
                .generate_image(prompt, Some(aspect_ratio), None)
                .await
                .map_err(|error| error.to_string())?;
            Ok(MediaImage {
                data_base64: generated.data_base64,
                mime_type: generated.mime_type,
            })
        })
    }

    fn edit_image<'a>(
        &'a self,
        prompt: &'a str,
        image_data_urls: &'a [String],
        aspect_ratio: &'a str,
    ) -> MediaFuture<'a, Result<MediaImage, String>> {
        Box::pin(async move {
            let edited = self
                .client
                .edit_image(prompt, image_data_urls, Some(aspect_ratio), None)
                .await
                .map_err(|error| error.to_string())?;
            Ok(MediaImage {
                data_base64: edited.data_base64,
                mime_type: edited.mime_type,
            })
        })
    }

    fn generate_video<'a>(
        &'a self,
        request: &'a MediaVideoRequest,
    ) -> MediaFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(async move {
            let wire = VideoGenerationRequest {
                prompt: request.prompt.clone(),
                model: None,
                duration: request.duration,
                aspect_ratio: request.aspect_ratio.clone(),
                resolution: request.resolution.clone(),
                image_url: request.image_url.clone(),
                reference_images: request.reference_images.clone(),
                reference_voices: request.reference_voices.clone(),
                first_frame: request.first_frame.clone(),
                last_frame: request.last_frame.clone(),
                keyframes: request.keyframes.clone(),
            };
            self.client
                .generate_video(&wire)
                .await
                .map_err(|error| error.to_string())
        })
    }
}

#[derive(Clone)]
struct GrokToolAdapter {
    engine: Engine,
    spec: GrokToolSpec,
}

impl Tool for GrokToolAdapter {
    fn definition(&self) -> ToolDefinition {
        let name = if mutated(Mutation::ToolSchemaNameMismatch)
            && self.spec.name == "run_terminal_command"
        {
            "bash".to_owned()
        } else {
            self.spec.name.clone()
        };
        ToolDefinition::function(
            name,
            self.spec.description.clone(),
            self.spec.parameters.clone(),
        )
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> ToolCallFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let args: Value = input.decode_json()?;
            let environment =
                SessionEnvironment::new(context.session_id(), context.root_session_id());
            match self
                .engine
                .run(Some(&environment), &self.spec.name, &args)
                .await
            {
                Ok(ToolRunOutput::Text(text)) => Ok(ToolOutput::text(text)),
                Ok(ToolRunOutput::Image {
                    text,
                    mime,
                    data_base64,
                }) => Ok(ToolOutput::content(vec![
                    ToolOutputContent::InputText { text },
                    ToolOutputContent::InputImage {
                        image_url: format!("data:{mime};base64,{data_base64}"),
                        detail: ImageDetail::Auto,
                    },
                ])),
                Ok(ToolRunOutput::Pdf {
                    text,
                    data_base64,
                    filename,
                }) => Ok(ToolOutput::content(vec![
                    ToolOutputContent::InputText { text },
                    ToolOutputContent::InputFile {
                        file_data: format!("data:application/pdf;base64,{data_base64}"),
                        filename,
                        detail: None,
                    },
                ])),
                Err(error) => Ok(ToolOutput::error(error)),
            }
        })
    }
}

pub fn local_tools(engine: Engine) -> Result<Tools, ToolsBuildError> {
    let mut builder = Tools::builder().without_defaults();
    let media_names: &[&str] = if engine.has_media() {
        &MEDIA_NAMES
    } else {
        &[]
    };
    for &name in NAMES.iter().chain(media_names.iter()) {
        let desc = description(name).unwrap_or_default();
        let params = parameters(name).unwrap_or_else(|| serde_json::json!({"type": "object"}));
        builder = builder.tool(GrokToolAdapter {
            engine: engine.clone(),
            spec: GrokToolSpec {
                name: name.to_owned(),
                description: desc.to_owned(),
                parameters: params,
            },
        });
    }
    builder.build()
}

pub fn host_tools(
    workspace: PathBuf,
    files: Arc<dyn FileHost>,
    shell: Arc<dyn ShellExecutor>,
) -> Result<Tools, ToolsBuildError> {
    local_tools(Engine::new(shell, files, workspace))
}
