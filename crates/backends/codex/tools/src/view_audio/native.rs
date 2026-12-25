use std::path::{Path, PathBuf};

use nanocode_tools::ToolDefinition;

use super::{
    super::{
        StandardTool, Tool, ToolContext, ToolInput, ToolOutput, ToolResult, bounded_file,
        view_image::host::resolve,
    },
    host::{ViewAudioArguments, output},
};

pub(crate) struct ViewAudioHandler {
    workspace: PathBuf,
}

impl ViewAudioHandler {
    pub(crate) const fn new(workspace: PathBuf) -> Self {
        Self { workspace }
    }
}

impl Tool for ViewAudioHandler {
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
    ) -> std::pin::Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let arguments = input.decode_json::<ViewAudioArguments>()?;
            let path = resolve(&self.workspace, Path::new(&arguments.path));
            let limit = nanocode_audio::MAX_AUDIO_RAW_BYTES as u64;
            let bytes = match bounded_file::read(&path, "audio", limit, oversized_audio_error).await
            {
                Ok(bytes) => bytes,
                Err(error) => return Ok(error),
            };
            Ok(output(&path, &bytes, arguments.sample_rate))
        })
    }
}

fn oversized_audio_error(path: &Path, raw_bytes: u64, raw_limit: u64) -> ToolOutput {
    ToolOutput::error(format!(
        "audio at `{}` is {raw_bytes} bytes, exceeding the {raw_limit}-byte limit for a \
         50 MiB inline audio data URL; transcode or trim it and call view_audio on the smaller file",
        path.display(),
    ))
}
