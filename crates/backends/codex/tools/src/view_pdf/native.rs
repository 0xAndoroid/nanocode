use std::path::{Path, PathBuf};

use nanocode_tools::ToolDefinition;

use super::{
    super::{
        StandardTool, Tool, ToolContext, ToolInput, ToolOutput, ToolResult, bounded_file,
        view_image::host::resolve,
    },
    host::{ViewPdfArguments, output},
};

pub(crate) struct ViewPdfHandler {
    workspace: PathBuf,
}

impl ViewPdfHandler {
    pub(crate) const fn new(workspace: PathBuf) -> Self {
        Self { workspace }
    }
}

impl Tool for ViewPdfHandler {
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
    ) -> std::pin::Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let arguments = input.decode_json::<ViewPdfArguments>()?;
            let path = resolve(&self.workspace, Path::new(&arguments.path));
            let limit = nanocode_image::pdf::MAX_PDF_RAW_BYTES as u64;
            let bytes = match bounded_file::read(&path, "PDF", limit, oversized_pdf_error).await {
                Ok(bytes) => bytes,
                Err(error) => return Ok(error),
            };
            Ok(output(&path, &bytes, arguments.detail))
        })
    }
}

fn oversized_pdf_error(path: &Path, raw_bytes: u64, raw_limit: u64) -> ToolOutput {
    ToolOutput::error(format!(
        "PDF at `{}` is {raw_bytes} bytes, exceeding the {raw_limit}-byte inline PDF limit; \
         split the needed pages into a smaller PDF and call view_pdf",
        path.display(),
    ))
}
