use crate::{Format, guess_format};
use nanocode_sys::base64::STANDARD;
use nanocode_types_core::tools::{ToolOutputBody, ToolOutputContent};
use std::fmt::Write as _;

const MAX_VERBATIM_IMAGE_CHARS: usize = 1_000;
const MIME_LINE: usize = 76;
const PEM_LINE: usize = 64;

pub fn omit_image_data(body: &mut ToolOutputBody) {
    match body {
        ToolOutputBody::Text(text) => omit_image_data_from_text(text),
        ToolOutputBody::Content(items) => {
            for item in items {
                if let ToolOutputContent::InputText { text } = item {
                    omit_image_data_from_text(text);
                }
            }
        }
    }
}

pub fn omit_image_data_from_text(text: &mut String) {
    if text.len() <= MAX_VERBATIM_IMAGE_CHARS {
        return;
    }
    let mut result = String::new();
    let mut copied = 0;
    let mut at = 0;
    let bytes = text.as_bytes();
    while at < bytes.len() {
        if bytes[at] == b'\\' && matches!(bytes.get(at + 1), Some(b'n' | b'r' | b't')) {
            at += 2;
            continue;
        }
        if !base64(bytes[at]) {
            at += 1;
            continue;
        }
        let start = at;
        let url = data_url(&text[start..]);
        let data = start + url.map_or(0, |(_, offset)| offset);
        at = data
            + bytes[data..]
                .iter()
                .take_while(|&&byte| base64(byte))
                .count();
        if at == data {
            continue;
        }
        let Some(mime) = url
            .map(|(mime, _)| mime)
            .or_else(|| image_signature(&bytes[data..at]))
        else {
            continue;
        };
        let width = at - data;
        let mut size = width;
        if matches!(width, PEM_LINE | MIME_LINE) {
            while let Some(line) = ["\r\n", "\n", r"\r\n", r"\n"]
                .into_iter()
                .find_map(|newline| text[at..].strip_prefix(newline))
            {
                let count = line
                    .bytes()
                    .take_while(|&byte| base64(byte) || byte == b'=')
                    .count();
                if count == 0 || count > width || count % 4 != 0 {
                    break;
                }
                at = text.len() - line.len() + count;
                size += count;
                if count != width || line[..count].ends_with('=') {
                    break;
                }
            }
        }
        for _ in 0..2 {
            if bytes.get(at) != Some(&b'=') {
                break;
            }
            at += 1;
            size += 1;
        }
        if size <= MAX_VERBATIM_IMAGE_CHARS {
            continue;
        }
        result.push_str(&text[copied..start]);
        let _ = write!(result, "[{mime}, {size} encoded bytes omitted]");
        copied = at;
    }
    if copied != 0 {
        result.push_str(&text[copied..]);
        *text = result;
    }
}

const fn base64(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/')
}

fn data_url(text: &str) -> Option<(&str, usize)> {
    let prefix = "data:image/";
    if !text.get(..prefix.len())?.eq_ignore_ascii_case(prefix) {
        return None;
    }
    let end = text.find(|c: char| !c.is_ascii_alphanumeric() && !"!#$&^_.+%-/:;=".contains(c))?;
    let header = &text[..end];
    if !text[end..].starts_with(',') || !header.rsplit_once(';')?.1.eq_ignore_ascii_case("base64") {
        return None;
    }
    Some((
        header[crate::DATA_URL_PREFIX.len()..].split_once(';')?.0,
        end + 1,
    ))
}

fn image_signature(run: &[u8]) -> Option<&'static str> {
    let header = STANDARD.decode(run.get(..16)?).ok()?;
    match guess_format(&header)? {
        format @ (Format::Png | Format::Jpeg | Format::Gif | Format::WebP | Format::Avif) => {
            Some(format.mime_type())
        }
        _ => None,
    }
}
