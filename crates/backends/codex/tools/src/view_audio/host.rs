use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode_process_contracts::FileHost;
use nanocode_tools::ToolDefinition;
use serde::Deserialize;
use serde_json::json;

use super::super::{
    StandardTool, Tool, ToolContext, ToolInput, ToolOutput, ToolOutputContent, ToolResult,
    view_image::host::resolve,
};

pub(crate) struct HostViewAudioHandler {
    workspace: PathBuf,
    files: Arc<dyn FileHost>,
}

impl HostViewAudioHandler {
    pub(crate) const fn new(workspace: PathBuf, files: Arc<dyn FileHost>) -> Self {
        Self { workspace, files }
    }
}

impl Tool for HostViewAudioHandler {
    fn definition(&self) -> ToolDefinition {
        StandardTool::ViewAudio.definition()
    }

    fn supports_parallel_tool_calls(&self) -> bool {
        true
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        _context: ToolContext<'life1>,
    ) -> nanocode_tools::ToolCallFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let arguments = input.decode_json::<ViewAudioArguments>()?;
            let path = resolve(&self.workspace, Path::new(&arguments.path));
            let bytes = match self.files.read_bytes(&path).await {
                Ok(Some(bytes)) => bytes,
                Ok(None) => {
                    return Ok(ToolOutput::error(format!(
                        "unable to locate audio file at `{}`: No such file or directory",
                        path.display()
                    )));
                }
                Err(error) => {
                    return Ok(ToolOutput::error(format!(
                        "unable to read audio file at `{}`: {error}",
                        path.display()
                    )));
                }
            };
            Ok(output(&path, &bytes, arguments.sample_rate))
        })
    }
}

#[derive(Deserialize)]
pub(crate) struct ViewAudioArguments {
    pub(crate) path: String,
    #[serde(default)]
    pub(crate) sample_rate: Option<u32>,
}

pub(crate) fn output(path: &Path, bytes: &[u8], sample_rate: Option<u32>) -> ToolOutput {
    let loaded = match nanocode_audio::load_audio_for_prompt(path, bytes, sample_rate) {
        Ok(loaded) => loaded,
        Err(error) => {
            return ToolOutput::error(format!(
                "unable to process audio at `{}`: {error}",
                path.display()
            ));
        }
    };
    let info = loaded.info;
    let mut metadata = json!({
        "media_type": info.media_type.canonical_mime(),
        "duration_seconds": info.duration_seconds,
        "raw_bytes": info.raw_bytes,
        "decoded_bytes": info.decoded_bytes,
    });
    if let Some(rate) = info.sample_rate {
        metadata["sample_rate"] = json!(rate);
    }
    if let Some(channels) = info.channels {
        metadata["channels"] = json!(channels);
    }
    let summary = format!(
        "loaded audio `{}` ({}, {:.2}s, {} raw bytes)",
        path.display(),
        info.media_type.canonical_mime(),
        info.duration_seconds,
        info.raw_bytes,
    );
    let mut out = ToolOutput::content(vec![ToolOutputContent::InputAudio {
        audio_url: loaded.audio_url,
        format: loaded.format,
    }])
    .with_structured_result(metadata);
    out.event_text = Some(summary);
    out
}
