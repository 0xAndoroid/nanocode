use crate::types::{PiContent, PiToolSpec};
pub use nanocode_backend_pi_tools::{HAND_TOOLS, host_tools, local_tools};
use nanocode_backend_pi_tools::{description, parameters};
use nanocode_tool_contracts::{ToolOutput, ToolOutputBody, ToolOutputContent};

#[must_use]
pub fn builtin_tool_specs() -> Vec<PiToolSpec> {
    HAND_TOOLS
        .iter()
        .filter_map(|name| {
            Some(PiToolSpec {
                name: (*name).to_owned(),
                description: description(name)?.to_owned(),
                parameters: parameters(name)?,
            })
        })
        .collect()
}

#[must_use]
pub fn tool_output_to_pi_content(output: &ToolOutput) -> (Vec<PiContent>, bool) {
    let is_error = !output.success;
    let mut content = Vec::new();
    match &output.output {
        ToolOutputBody::Text(text) => {
            content.push(PiContent::Text { text: text.clone() });
        }
        ToolOutputBody::Content(items) => {
            for item in items {
                match item {
                    ToolOutputContent::InputText { text } => {
                        if !text.is_empty() {
                            content.push(PiContent::Text { text: text.clone() });
                        }
                    }
                    ToolOutputContent::InputImage { image_url, .. } => {
                        if !crate::sim::mutated(crate::sim::Mutation::PythonOnlyNoImage)
                            && let Some(rest) = image_url.strip_prefix("data:")
                            && let Some((mime_part, data)) = rest.split_once(";base64,")
                        {
                            content.push(PiContent::Image {
                                mime_type: mime_part.to_owned(),
                                data: data.to_owned(),
                            });
                        }
                    }
                    ToolOutputContent::InputFile {
                        file_data,
                        filename,
                        ..
                    } => {
                        if !crate::sim::mutated(crate::sim::Mutation::ToolFileDropped) {
                            content.push(PiContent::from_file_data(file_data, filename.as_deref()));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for block in &mut content {
        if let PiContent::Text { text } = block {
            nanocode_tool_host::image::omit_image_data_from_text(text);
        }
    }
    if content.is_empty() {
        content.push(PiContent::Text {
            text: String::new(),
        });
    }
    (content, is_error)
}
