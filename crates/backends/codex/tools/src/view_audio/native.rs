use std::path::{Path, PathBuf};

use nanocode_io::{AsyncRead, AsyncReadExt};
use nanocode_tools::ToolDefinition;

use super::{
    super::{
        StandardTool, Tool, ToolContext, ToolInput, ToolOutput, ToolResult,
        view_image::host::resolve,
    },
    host::{ViewAudioArguments, output},
};

pub(crate) struct ViewAudioHandler {
    workspace: PathBuf,
    max_wire_bytes: Option<u64>,
}

impl ViewAudioHandler {
    pub(crate) const fn new(workspace: PathBuf) -> Self {
        Self {
            workspace,
            max_wire_bytes: None,
        }
    }

    pub(crate) const fn with_wire_limit(workspace: PathBuf, max_wire_bytes: u64) -> Self {
        Self {
            workspace,
            max_wire_bytes: Some(max_wire_bytes),
        }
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
            let mut file = match nanocode_executor::fs::File::open(&path).await {
                Ok(file) => file,
                Err(error) => {
                    return Ok(ToolOutput::error(format!(
                        "unable to locate audio file at `{}`: {error}",
                        path.display()
                    )));
                }
            };
            let metadata = match file.metadata().await {
                Ok(metadata) if metadata.is_file() => metadata,
                Ok(_) => {
                    return Ok(ToolOutput::error(format!(
                        "audio path `{}` is not a file",
                        path.display()
                    )));
                }
                Err(error) => {
                    return Ok(ToolOutput::error(format!(
                        "unable to locate audio file at `{}`: {error}",
                        path.display()
                    )));
                }
            };
            let inline_raw_limit = nanocode_audio::MAX_AUDIO_RAW_BYTES as u64;
            let raw_limit = self.max_wire_bytes.map_or(inline_raw_limit, |wire| {
                max_raw_bytes(wire).min(inline_raw_limit)
            });
            if metadata.len() > raw_limit {
                return Ok(oversized_audio_error(
                    &path,
                    metadata.len(),
                    raw_limit,
                    self.max_wire_bytes,
                ));
            }
            let bytes = match read_bounded(&mut file, metadata.len(), raw_limit).await {
                Ok(BoundedRead::Complete(bytes)) => bytes,
                Ok(BoundedRead::TooLarge) => {
                    return Ok(oversized_audio_error(
                        &path,
                        raw_limit.saturating_add(1),
                        raw_limit,
                        self.max_wire_bytes,
                    ));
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

const DATA_URL_PREFIX_BYTES: u64 = "data:audio/mpeg;base64,".len() as u64;
const VIEW_AUDIO_WIRE_HEADROOM_BYTES: u64 = 4 * 1024;
const INITIAL_AUDIO_READ_CAPACITY_BYTES: u64 = 64 * 1024;

fn max_raw_bytes(max_wire_bytes: u64) -> u64 {
    let fixed_bytes = DATA_URL_PREFIX_BYTES.saturating_add(VIEW_AUDIO_WIRE_HEADROOM_BYTES);
    max_wire_bytes
        .saturating_sub(fixed_bytes)
        .checked_div(4)
        .unwrap_or(0)
        .saturating_mul(3)
}

enum BoundedRead {
    Complete(Vec<u8>),
    TooLarge,
}

async fn read_bounded(
    reader: &mut (impl AsyncRead + Unpin),
    expected_bytes: u64,
    max_raw_bytes: u64,
) -> std::io::Result<BoundedRead> {
    let read_limit = max_raw_bytes.saturating_add(1);
    let initial_capacity = usize::try_from(
        expected_bytes
            .min(read_limit)
            .min(INITIAL_AUDIO_READ_CAPACITY_BYTES),
    )
    .unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_capacity);
    reader.take(read_limit).read_to_end(&mut bytes).await?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_raw_bytes {
        Ok(BoundedRead::TooLarge)
    } else {
        Ok(BoundedRead::Complete(bytes))
    }
}

fn oversized_audio_error(
    path: &Path,
    raw_bytes: u64,
    raw_limit: u64,
    max_wire_bytes: Option<u64>,
) -> ToolOutput {
    if let Some(wire_limit) = max_wire_bytes
        && max_raw_bytes(wire_limit) < nanocode_audio::MAX_AUDIO_RAW_BYTES as u64
    {
        ToolOutput::error(format!(
            "audio at `{}` is {raw_bytes} bytes, exceeding the {raw_limit}-byte raw limit for the \
             {wire_limit}-byte tool frame; transcode or trim it (for example to mono 16kHz MP3/OGG \
             with ffmpeg) and call view_audio on the smaller file",
            path.display(),
        ))
    } else {
        ToolOutput::error(format!(
            "audio at `{}` is {raw_bytes} bytes, exceeding the {raw_limit}-byte limit for a \
             50 MiB inline audio data URL; transcode or trim it and call view_audio on the smaller file",
            path.display(),
        ))
    }
}
