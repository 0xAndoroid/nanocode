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
                Ok(output(&path, bytes, detail).await)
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

pub(crate) fn detail(detail: Option<&str>) -> Result<Option<ImageDetail>, ToolOutput> {
    detail
        .map(|value| nanocode_image::parse_image_detail(Some(value)))
        .transpose()
        .map_err(ToolOutput::error)
}

pub(crate) async fn output(path: &Path, bytes: Vec<u8>, detail: Option<ImageDetail>) -> ToolOutput {
    if bytes.starts_with(b"%PDF-")
        && !crate::sim::mutated(crate::sim::Mutation::ViewPdfDecodedAsImage)
    {
        if detail.is_some() {
            return ToolOutput::error("detail is only applicable to image files");
        }
        let mut output = crate::view_pdf::host::output(path, &bytes, None);
        if crate::sim::mutated(crate::sim::Mutation::NestedPdfHidden) {
            output.metadata = None;
        }
        return output;
    }
    let detail = detail.unwrap_or(ImageDetail::High);
    let image_url = match nanocode_image::prepare_file(path, bytes, detail, None).await {
        Ok(image) => image.into_data_url(),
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
