use crate::path::{lenient_i64, lenient_u64, resolve_workspace_path};
use nanocode_process_contracts::FileHost;
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;

pub const READ_FILE_MAX_TOKENS: usize = 25_000;
pub const READ_FILE_MAX_BYTES: usize = READ_FILE_MAX_TOKENS * 4;
pub const MAX_LINES_READ: usize = 1_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadOutput {
    Text(String),
    Image {
        text: String,
        mime: &'static str,
        data_base64: String,
    },
    Pdf {
        text: String,
        data_base64: String,
        filename: Option<String>,
    },
}

pub async fn run(
    files: &dyn FileHost,
    workspace: &Path,
    args: &Value,
) -> Result<ReadOutput, String> {
    let target = args
        .get("target_file")
        .or_else(|| args.get("file_path"))
        .or_else(|| args.get("path"))
        .and_then(Value::as_str)
        .ok_or_else(|| "read_file requires target_file".to_owned())?;
    let resolved = resolve_workspace_path(workspace, target);
    let Some(bytes) = files.read_bytes(&resolved).await? else {
        return Err(format!("File not found: {}", resolved.display()));
    };

    if let Some(mime) = detect_image_mime(&bytes) {
        let data_base64 = encode_base64(&bytes);
        return Ok(ReadOutput::Image {
            text: format!("Read image file [{}] ({} bytes)", mime, bytes.len()),
            mime,
            data_base64,
        });
    }
    if bytes.starts_with(b"%PDF-") {
        let data_base64 = encode_base64(&bytes);
        let filename = resolved
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned);
        return Ok(ReadOutput::Pdf {
            text: format!("Read PDF file ({} bytes)", bytes.len()),
            data_base64,
            filename,
        });
    }

    let content = String::from_utf8(bytes)
        .map_err(|_| format!("File is not valid UTF-8 text: {}", resolved.display()))?;
    let whole_file = is_whole_read_file(&resolved) && content.len() <= READ_FILE_MAX_BYTES;
    let offset = if whole_file {
        None
    } else {
        lenient_i64(args.get("offset"))
    };
    let limit = if whole_file {
        None
    } else {
        Some(
            lenient_u64(args.get("limit"))
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(MAX_LINES_READ),
        )
    };
    Ok(ReadOutput::Text(format_read_window(
        &content,
        offset,
        limit,
        READ_FILE_MAX_BYTES,
    )))
}

fn is_whole_read_file(path: &Path) -> bool {
    matches!(
        path.file_name().and_then(|name| name.to_str()),
        Some("SKILL.md" | "AGENTS.md" | "CLAUDE.md")
    )
}

#[must_use]
pub fn format_read_window(
    file_content: &str,
    offset: Option<i64>,
    limit: Option<usize>,
    budget_bytes: usize,
) -> String {
    let total_lines = count_total_lines(file_content);
    let formatted = extract_anchored_lines(file_content, offset, limit, total_lines);
    if formatted.len() <= budget_bytes {
        return formatted;
    }
    let full_len = formatted.len();
    let kept = lines_within_byte_budget(&formatted, budget_bytes);
    let start_line = resolve_read_start_line(file_content, offset);
    let mut bounded = extract_anchored_lines(file_content, offset, Some(kept), total_lines);
    let end_line = start_line + kept.saturating_sub(1);
    let next_offset = start_line + kept;
    let truncated_bytes = full_len.saturating_sub(bounded.len());
    let _ = write!(
        &mut bounded,
        "\n... [{truncated_bytes} characters truncated; file has {total_lines} total lines; showing lines {start_line}-{end_line}; rerun with offset={next_offset}] ..."
    );
    bounded
}

fn count_total_lines(content: &str) -> usize {
    if content.is_empty() {
        return 0;
    }
    let count = content.split_inclusive('\n').count();
    if content.ends_with('\n') {
        count + 1
    } else {
        count
    }
}

fn resolve_read_start_line(content: &str, offset: Option<i64>) -> usize {
    let raw = offset.unwrap_or(1);
    if raw == 0 {
        return 1;
    }
    if raw > 0 {
        return usize::try_from(raw).unwrap_or(1);
    }
    let fields = content.split('\n').count();
    let base = if !content.is_empty() && !content.ends_with('\n') {
        fields + 1
    } else {
        fields
    };
    let back = usize::try_from(raw.unsigned_abs()).unwrap_or(usize::MAX);
    base.saturating_sub(back).saturating_add(1).max(1)
}

fn extract_anchored_lines(
    content: &str,
    offset: Option<i64>,
    limit: Option<usize>,
    total_lines: usize,
) -> String {
    let mut output = String::new();
    let skip = resolve_read_start_line(content, offset).saturating_sub(1);
    let take = limit.unwrap_or(usize::MAX);
    let mut first_visible = true;
    let split_count = content.split_inclusive('\n').count();
    let has_trailing_empty = !content.is_empty() && content.ends_with('\n');

    if content.is_empty() && total_lines > 0 && skip == 0 && take > 0 {
        output.push_str("1→");
        return output;
    }

    for (index, raw_line) in content
        .split_inclusive('\n')
        .enumerate()
        .skip(skip)
        .take(take)
    {
        let line = strip_line_ending(raw_line);
        if !first_visible {
            output.push('\n');
        }
        let line_number = index + 1;
        if first_visible || line_number.is_multiple_of(10) {
            let _ = write!(&mut output, "{line_number}→{line}");
        } else {
            output.push_str(line);
        }
        first_visible = false;
    }

    if has_trailing_empty {
        let trailing_index = split_count;
        if trailing_index >= skip && trailing_index < skip.saturating_add(take) {
            let line_number = trailing_index + 1;
            if !first_visible {
                output.push('\n');
            }
            if first_visible || line_number.is_multiple_of(10) {
                let _ = write!(&mut output, "{line_number}→");
            }
        }
    }
    output
}

fn strip_line_ending(line: &str) -> &str {
    let Some(stripped) = line.strip_suffix('\n') else {
        return line;
    };
    stripped.strip_suffix('\r').unwrap_or(stripped)
}

fn lines_within_byte_budget(content: &str, budget: usize) -> usize {
    let mut used = 0_usize;
    let mut kept = 0_usize;
    for line in content.split_inclusive('\n') {
        used += line.len();
        if used > budget && kept > 0 {
            break;
        }
        kept += 1;
    }
    kept.max(1)
}

fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut index = 0_usize;
    while index + 3 <= input.len() {
        let block = ((u32::from(input[index])) << 16)
            | ((u32::from(input[index + 1])) << 8)
            | u32::from(input[index + 2]);
        out.push(TABLE[((block >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((block >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((block >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(block & 0x3F) as usize] as char);
        index += 3;
    }
    let rem = input.len() - index;
    if rem == 1 {
        let block = u32::from(input[index]) << 16;
        out.push(TABLE[((block >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((block >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let block = (u32::from(input[index]) << 16) | (u32::from(input[index + 1]) << 8);
        out.push(TABLE[((block >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((block >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((block >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}
