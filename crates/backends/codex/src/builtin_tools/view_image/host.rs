use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode_process_contracts::FileHost;
use nanocode_tools::ToolDefinition;
use serde::Deserialize;
use serde_json::json;

use super::super::{
    ImageDetail, StandardTool, Tool, ToolContext, ToolInput, ToolOutput, ToolOutputContent,
    ToolResult,
};

pub(crate) struct HostViewImageHandler {
    workspace: PathBuf,
    files: Arc<dyn FileHost>,
}

impl HostViewImageHandler {
    pub(crate) const fn new(workspace: PathBuf, files: Arc<dyn FileHost>) -> Self {
        Self { workspace, files }
    }
}

impl Tool for HostViewImageHandler {
    fn definition(&self) -> ToolDefinition {
        StandardTool::ViewImage.definition()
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
            let output: ToolResult = {
                let arguments = input.decode_json::<ViewImageArguments>()?;
                let detail = match detail(arguments.detail.as_deref()) {
                    Ok(detail) => detail,
                    Err(error) => return Ok(error),
                };
                let path = resolve(&self.workspace, Path::new(&arguments.path));
                let bytes = match self.files.read_bytes(&path).await {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) => {
                        return Ok(ToolOutput::error(format!(
                            "unable to locate image at `{}`: No such file or directory",
                            path.display()
                        )));
                    }
                    Err(error) => {
                        return Ok(ToolOutput::error(format!(
                            "unable to read image at `{}`: {error}",
                            path.display()
                        )));
                    }
                };
                Ok(output(&path, bytes, detail))
            };
            output
        })
    }
}

#[derive(Deserialize)]
pub(crate) struct ViewImageArguments {
    pub(crate) path: String,
    #[serde(default)]
    pub(crate) detail: Option<String>,
}

pub(crate) fn detail(detail: Option<&str>) -> Result<ImageDetail, ToolOutput> {
    match detail {
        None | Some("high") => Ok(ImageDetail::High),
        Some("original") => Ok(ImageDetail::Original),
        Some(detail) => Err(ToolOutput::error(format!(
            "view_image.detail only supports `high` or `original`; omit `detail` for default high resized behavior, got `{detail}`"
        ))),
    }
}

const MAX_PDF_BYTES: usize = 50 * 1000 * 1000;

fn pdf_output(path: &Path, bytes: &[u8]) -> ToolOutput {
    if bytes.len() > MAX_PDF_BYTES {
        return ToolOutput::error(format!(
            "PDF at `{}` is {} bytes, over the {MAX_PDF_BYTES}-byte limit for a file sent to the model",
            path.display(),
            bytes.len()
        ));
    }
    ToolOutput::content(vec![ToolOutputContent::InputFile {
        file_data: format!(
            "data:application/pdf;base64,{}",
            nanocode_sys::base64::STANDARD.encode(bytes)
        ),
        filename: path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned()),
    }])
}

pub(crate) fn output(path: &Path, bytes: Vec<u8>, detail: ImageDetail) -> ToolOutput {
    if bytes.starts_with(b"%PDF-")
        && !crate::sim::mutated(crate::sim::Mutation::ViewPdfDecodedAsImage)
    {
        return pdf_output(path, &bytes);
    }
    let image_url = match nanocode_image::load_for_prompt_data_url(path, bytes, detail) {
        Ok(image_url) => image_url,
        Err(error) => {
            return ToolOutput::error(format!(
                "unable to process image at `{}`: {error}",
                path.display()
            ));
        }
    };
    ToolOutput::content(vec![ToolOutputContent::InputImage {
        image_url: image_url.clone(),
        detail,
    }])
    .with_structured_result(json!({
        "image_url": image_url,
        "detail": detail,
    }))
}

pub(crate) fn resolve(workspace: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_owned()
    } else {
        workspace.join(path)
    }
}
