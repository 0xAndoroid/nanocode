use crate::path::{lenient_i64, lenient_u64, resolve_workspace_path};
use nanocode_process_contracts::FileHost;
use serde_json::Value;
use std::fmt::Write as _;
use std::path::{Component, Path};

pub const READ_FILE_MAX_TOKENS: usize = 25_000;
pub const READ_FILE_MAX_BYTES: usize = READ_FILE_MAX_TOKENS * 4;
pub const MAX_LINES_READ: usize = 1_000;
pub const MAX_IMAGE_PAYLOAD_BYTES: usize = 768 * 1024;
pub const MAX_IMAGE_RAW_BYTES: usize = 576 * 1024;
pub const MAX_PDF_BYTES: usize = 50 * 1024 * 1024;
const MIN_IMAGE_PIXELS: u64 = 512;
const MAX_PDF_PAGES_PER_CALL: usize = 20;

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
        if bytes.len() > MAX_IMAGE_RAW_BYTES {
            return Err(format!(
                "Image file {} is too large ({} bytes raw; maximum allowed is {} bytes raw / {} bytes encoded)",
                resolved.display(),
                bytes.len(),
                MAX_IMAGE_RAW_BYTES,
                MAX_IMAGE_PAYLOAD_BYTES
            ));
        }
        if let Some((w, h)) = parse_image_dimensions(&bytes, mime) {
            let px = u64::from(w) * u64::from(h);
            if px < MIN_IMAGE_PIXELS {
                return Err(format!(
                    "Image dimensions {w}x{h} ({px} pixels) are below the API minimum of {MIN_IMAGE_PIXELS} pixels"
                ));
            }
        }
        let data_base64 = encode_base64(&bytes);
        if data_base64.len() > MAX_IMAGE_PAYLOAD_BYTES {
            return Err(format!(
                "Encoded image payload for {} is {} bytes, exceeding maximum allowed {} bytes",
                resolved.display(),
                data_base64.len(),
                MAX_IMAGE_PAYLOAD_BYTES
            ));
        }
        return Ok(ReadOutput::Image {
            text: format!("Read image file [{}] ({} bytes)", mime, bytes.len()),
            mime,
            data_base64,
        });
    }
    if bytes.starts_with(b"%PDF-") {
        if bytes.len() > MAX_PDF_BYTES {
            return Err(format!(
                "PDF file {} is too large ({} bytes; maximum allowed is {} bytes)",
                resolved.display(),
                bytes.len(),
                MAX_PDF_BYTES
            ));
        }
        validate_pdf_format(args)?;
        validate_pdf_pages(args)?;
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

fn validate_pdf_format(args: &Value) -> Result<(), String> {
    let Some(raw) = args.get("format") else {
        return Ok(());
    };
    if raw.is_null() {
        return Ok(());
    }
    let Some(format) = raw.as_str() else {
        return Err("Invalid PDF format: expected \"image\" or \"text\"".to_owned());
    };
    match format {
        "image" | "text" => Ok(()),
        other => Err(format!(
            "Invalid PDF format {other:?}: expected \"image\" or \"text\""
        )),
    }
}

fn validate_pdf_pages(args: &Value) -> Result<(), String> {
    let Some(raw) = args.get("pages") else {
        return Ok(());
    };
    if raw.is_null() {
        return Ok(());
    }
    let Some(spec) = raw.as_str() else {
        return Err("Invalid PDF pages parameter: expected a page range string".to_owned());
    };
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let mut total_pages = 0_usize;
    for part in trimmed.split(',') {
        let seg = part.trim();
        if seg.is_empty() {
            return Err(format!("Invalid PDF pages range: {spec:?}"));
        }
        if let Some((start_str, end_str)) = seg.split_once('-') {
            let start = start_str
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|value| *value >= 1)
                .ok_or_else(|| format!("Invalid PDF pages range: {spec:?}"))?;
            let end_trimmed = end_str.trim();
            if end_trimmed.is_empty() {
                total_pages = total_pages.saturating_add(1);
            } else {
                let end = end_trimmed
                    .parse::<usize>()
                    .ok()
                    .filter(|value| *value >= start)
                    .ok_or_else(|| format!("Invalid PDF pages range: {spec:?}"))?;
                total_pages = total_pages.saturating_add(end - start + 1);
            }
        } else {
            let _page = seg
                .parse::<usize>()
                .ok()
                .filter(|value| *value >= 1)
                .ok_or_else(|| format!("Invalid PDF pages range: {spec:?}"))?;
            total_pages = total_pages.saturating_add(1);
        }
        if total_pages > MAX_PDF_PAGES_PER_CALL {
            return Err(format!(
                "PDF pages range {spec:?} requests more than the maximum of {MAX_PDF_PAGES_PER_CALL} pages per call"
            ));
        }
    }
    Ok(())
}

fn is_whole_read_file(path: &Path) -> bool {
    if matches!(
        path.file_name().and_then(|name| name.to_str()),
        Some("SKILL.md" | "AGENTS.md" | "CLAUDE.md")
    ) {
        return true;
    }
    let is_md = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
    is_md
        && path
            .components()
            .any(|component| matches!(component, Component::Normal(part) if part == "skills"))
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

fn parse_image_dimensions(bytes: &[u8], mime: &str) -> Option<(u32, u32)> {
    match mime {
        "image/png" => parse_png_dimensions(bytes),
        "image/jpeg" => parse_jpeg_dimensions(bytes),
        "image/webp" => parse_webp_dimensions(bytes),
        _ => None,
    }
}

fn parse_png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Some((width, height))
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut pos = 2_usize;
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
        if seg_len < 2 || pos + seg_len > bytes.len() {
            break;
        }
        if matches!(marker, 0xC0..=0xC2) && seg_len >= 7 {
            let height = u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]);
            let width = u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]);
            return Some((u32::from(width), u32::from(height)));
        }
        pos += seg_len;
    }
    None
}

fn parse_webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 16 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return None;
    }
    match &bytes[12..16] {
        b"VP8X" => {
            if bytes.len() < 30 {
                return None;
            }
            let width = 1
                + (u32::from(bytes[24])
                    | (u32::from(bytes[25]) << 8)
                    | (u32::from(bytes[26]) << 16));
            let height = 1
                + (u32::from(bytes[27])
                    | (u32::from(bytes[28]) << 8)
                    | (u32::from(bytes[29]) << 16));
            Some((width, height))
        }
        b"VP8 " => {
            if bytes.len() < 30 || bytes[23..26] != [0x9D, 0x01, 0x2A] {
                return None;
            }
            let width = u32::from(u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF);
            let height = u32::from(u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF);
            Some((width, height))
        }
        b"VP8L" => {
            if bytes.len() < 25 || bytes[20] != 0x2F {
                return None;
            }
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let width = (bits & 0x3FFF) + 1;
            let height = ((bits >> 14) & 0x3FFF) + 1;
            Some((width, height))
        }
        _ => None,
    }
}

pub(crate) fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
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

pub(crate) fn encode_base64(input: &[u8]) -> String {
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
