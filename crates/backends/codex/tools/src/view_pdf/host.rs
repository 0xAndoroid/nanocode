use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode_process_contracts::FileHost;
use nanocode_tools::ToolDefinition;
use nanocode_types::FileDetail;
use serde::Deserialize;
use serde_json::json;

use super::super::{
    StandardTool, Tool, ToolContext, ToolInput, ToolOutput, ToolOutputContent, ToolResult,
    view_image::host::resolve,
};

pub(crate) struct HostViewPdfHandler {
    workspace: PathBuf,
    files: Arc<dyn FileHost>,
}

impl HostViewPdfHandler {
    pub(crate) const fn new(workspace: PathBuf, files: Arc<dyn FileHost>) -> Self {
        Self { workspace, files }
    }
}

impl Tool for HostViewPdfHandler {
    fn definition(&self) -> ToolDefinition {
        StandardTool::ViewPdf.definition()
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
            let arguments = input.decode_json::<ViewPdfArguments>()?;
            let path = resolve(&self.workspace, Path::new(&arguments.path));
            let bytes = match self.files.read_bytes(&path).await {
                Ok(Some(bytes)) => bytes,
                Ok(None) => {
                    return Ok(ToolOutput::error(format!(
                        "unable to locate PDF file at `{}`: No such file or directory",
                        path.display()
                    )));
                }
                Err(error) => {
                    return Ok(ToolOutput::error(format!(
                        "unable to read PDF file at `{}`: {error}",
                        path.display()
                    )));
                }
            };
            Ok(output(&path, &bytes, arguments.detail))
        })
    }
}

#[derive(Deserialize)]
pub(crate) struct ViewPdfArguments {
    pub(crate) path: String,
    #[serde(default)]
    pub(crate) detail: Option<FileDetail>,
}

pub(crate) fn output(path: &Path, bytes: &[u8], detail: Option<FileDetail>) -> ToolOutput {
    let loaded = match nanocode_image::pdf::load_pdf_for_prompt(path, bytes) {
        Ok(loaded) => loaded,
        Err(error) => {
            return ToolOutput::error(format!(
                "unable to process PDF at `{}`: {error}",
                path.display()
            ));
        }
    };
    let info = loaded.info;
    let effective_detail = detail.unwrap_or_default();
    let mut metadata = json!({
        "filename": loaded.filename,
        "media_type": "application/pdf",
        "raw_bytes": info.raw_bytes,
        "detail": effective_detail.as_str(),
    });
    if let Some(pages) = info.estimated_pages {
        metadata["estimated_pages"] = json!(pages);
    }
    let pages_note = info
        .estimated_pages
        .map_or_else(String::new, |pages| format!(", ~{pages} pages"));
    let summary = format!(
        "loaded PDF `{}` ({} bytes{pages_note}, detail={})",
        path.display(),
        info.raw_bytes,
        effective_detail.as_str(),
    );
    let mut out = ToolOutput::content(vec![ToolOutputContent::InputFile {
        file_data: loaded.file_data,
        filename: Some(loaded.filename),
        detail,
    }])
    .with_structured_result(metadata)
    .with_metadata(json!({"forward_file_attachments": true}));
    out.event_text = Some(summary);
    out
}
