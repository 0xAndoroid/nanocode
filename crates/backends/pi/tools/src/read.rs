use crate::path::{home_dir, resolve_to_cwd};
use crate::truncate::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, TruncatedBy, format_size, truncate_head,
};
use nanocode_image::Format;
use nanocode_process_contracts::{FileHost, SessionContext};
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadOutput {
    Text(String),
    Image {
        text: String,
        mime: &'static str,
        data_base64: String,
        detail: nanocode_image::ImageDetail,
    },
    Pdf {
        text: String,
        data_base64: String,
        filename: Option<String>,
    },
}

fn number_arg(args: &Value, key: &str) -> Option<usize> {
    let value = args.get(key)?;
    if let Some(unsigned) = value.as_u64() {
        return usize::try_from(unsigned).ok();
    }
    if let Some(signed) = value.as_i64() {
        return (signed >= 0).then(|| usize::try_from(signed).ok()).flatten();
    }
    value
        .as_f64()
        .filter(|num| num.is_finite() && *num >= 0.0)
        .map(|num| num.trunc() as usize)
}

pub async fn run(
    context: &SessionContext,
    files: &dyn FileHost,
    cwd: &Path,
    args: &Value,
) -> Result<ReadOutput, String> {
    run_with_spill(context, files, cwd, args, true).await
}

pub(crate) async fn run_with_spill(
    context: &SessionContext,
    files: &dyn FileHost,
    cwd: &Path,
    args: &Value,
    allow_spill: bool,
) -> Result<ReadOutput, String> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| "Missing required parameter: path".to_owned())?;
    let offset = number_arg(args, "offset");
    let limit = number_arg(args, "limit");
    let absolute_path = resolve_to_cwd(raw_path, cwd, home_dir(context).as_deref());

    let bytes = files
        .read_bytes(&absolute_path)
        .await?
        .ok_or_else(|| format!("ENOENT: no such file or directory, open '{}'", absolute_path.display()))?;

    if matches!(
        nanocode_image::guess_format(&bytes),
        Some(Format::Png | Format::Jpeg | Format::Gif | Format::WebP | Format::Bmp)
    ) {
        let detail = args
            .get("detail")
            .map(|value| value.as_str().ok_or("detail must be a string"))
            .transpose()?;
        let detail = nanocode_image::parse_image_detail(detail)?;
        let image = nanocode_image::prepare_file(&absolute_path, bytes, detail, None).await?;
        return Ok(ReadOutput::Image {
            text: format!("Read image file [{}]", image.mime),
            mime: image.mime,
            data_base64: nanocode_sys::base64::STANDARD.encode(image.bytes),
            detail,
        });
    }
    if args.get("detail").is_some() {
        return Err("detail is only applicable to image files".into());
    }

    if bytes.starts_with(b"%PDF-") {
        return Ok(ReadOutput::Pdf {
            text: "Read PDF file [application/pdf]".to_owned(),
            data_base64: nanocode_sys::base64::STANDARD.encode(&bytes),
            filename: absolute_path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned()),
        });
    }

    let text_content = String::from_utf8_lossy(&bytes);
    let all_lines: Vec<&str> = text_content.split('\n').collect();
    let total_file_lines = all_lines.len();

    let start_line = offset.map_or(0, |value| value.saturating_sub(1));
    let start_line_display = start_line + 1;

    if start_line >= total_file_lines {
        return Err(format!(
            "Offset {} is beyond end of file ({total_file_lines} lines total)",
            offset.unwrap_or(start_line_display)
        ));
    }

    let (selected_content, user_limited_lines) = if let Some(limit_lines) = limit {
        let end_line = start_line.saturating_add(limit_lines).min(total_file_lines);
        let slice = all_lines[start_line..end_line].join("\n");
        (slice, Some(end_line - start_line))
    } else {
        (all_lines[start_line..].join("\n"), None)
    };

    let max_bytes = context.settings.file_read_bytes(DEFAULT_MAX_BYTES);
    #[cfg(not(target_family = "wasm"))]
    let (selected_content, spill) = nanocode_process::SpillOutput::prepare_file_with_spill(
        context,
        selected_content,
        0,
        allow_spill,
    );
    let truncation = truncate_head(&selected_content, DEFAULT_MAX_LINES, max_bytes);

    let output_text = if truncation.first_line_exceeds_limit {
        let first_line_size = format_size(all_lines.get(start_line).map_or(0, |line| line.len()));
        format!(
            "[Line {start_line_display} is {first_line_size}, exceeds {} limit. Use bash: sed -n '{start_line_display}p' {raw_path} | head -c {max_bytes}. Use offset={} to skip this line.]",
            format_size(max_bytes),
            start_line_display + 1
        )
    } else if truncation.truncated {
        let end_line_display = start_line_display + truncation.output_lines - 1;
        let next_offset = end_line_display + 1;
        if truncation.truncated_by == Some(TruncatedBy::Lines) {
            format!(
                "{}\n\n[Showing lines {start_line_display}-{end_line_display} of {total_file_lines}. Use offset={next_offset} to continue.]",
                truncation.content
            )
        } else {
            format!(
                "{}\n\n[Showing lines {start_line_display}-{end_line_display} of {total_file_lines} ({} limit). Use offset={next_offset} to continue.]",
                truncation.content,
                format_size(max_bytes)
            )
        }
    } else if let Some(limited) = user_limited_lines
        && start_line + limited < total_file_lines
    {
        let remaining = total_file_lines - (start_line + limited);
        let next_offset = start_line + limited + 1;
        format!(
            "{}\n\n[{remaining} more lines in file. Use offset={next_offset} to continue.]",
            truncation.content
        )
    } else {
        truncation.content
    };

    #[cfg(not(target_family = "wasm"))]
    if let Some(note) = spill {
        return Ok(ReadOutput::Text(output_text + "\n\n" + &note));
    }
    Ok(ReadOutput::Text(output_text))
}
