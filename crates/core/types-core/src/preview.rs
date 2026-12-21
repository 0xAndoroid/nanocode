use crate::tools::{ToolOutputBody, ToolOutputContent};
use serde::Serialize;
use serde_json::{Map, Value, json, value::RawValue};
use std::borrow::Cow;

pub const RESULT_BYTES: usize = 32 * 1024;
pub const PREVIEW_BYTES: usize = 16 * 1024;
pub const METADATA_BYTES: usize = 4096;

#[derive(Serialize)]
pub struct EventOutput<'a> {
    pub result: EventBody<'a>,
    pub structured_result: Cow<'a, Value>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub enum EventBody<'a> {
    Text(&'a str),
    Content(Vec<Value>),
}

impl<'a> EventOutput<'a> {
    #[must_use]
    pub fn new(
        body: &'a ToolOutputBody,
        structured: &'a Value,
        metadata: Option<&RawValue>,
    ) -> Self {
        Self::for_tool("", body, structured, metadata)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn for_tool(
        tool: &str,
        body: &'a ToolOutputBody,
        structured: &'a Value,
        metadata: Option<&RawValue>,
    ) -> Self {
        match body {
            ToolOutputBody::Text(text) => Self {
                result: EventBody::Text(text),
                structured_result: event_structured_result(Some(text), structured),
            },
            ToolOutputBody::Content(items) => {
                let metadata =
                    metadata.and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok());
                let images = items.iter().filter_map(|item| match item {
                    ToolOutputContent::InputImage { image_url, .. } => {
                        Some(split_image(image_url)?.1)
                    }
                    _ => None,
                });
                let provider_only = mask_event_images(tool, metadata.as_ref(), images);
                let items = items
                    .iter()
                    .map(|item| match item {
                        ToolOutputContent::EncryptedContent { encrypted_content } => {
                            opaque(encrypted_content)
                        }
                        ToolOutputContent::InputImage { image_url, detail }
                            if let Some((url, bytes)) = image_preview(image_url, provider_only) =>
                        {
                            json!({
                                "type": "input_image",
                                "image_url": url,
                                "detail": detail,
                                "encoded_bytes": bytes,
                            })
                        }
                        ToolOutputContent::InputAudio { audio_url, format }
                            if let Some((url, bytes)) = data_url_preview(audio_url) =>
                        {
                            let mut item = json!({
                                "type": "input_audio",
                                "audio_url": url,
                                "encoded_bytes": bytes,
                            });
                            if let Some(format) = format {
                                item["format"] = json!(format);
                            }
                            item
                        }
                        ToolOutputContent::InputFile {
                            file_data,
                            filename,
                            detail,
                        } if let Some((url, bytes)) = data_url_preview(file_data) => {
                            let mut item = json!({
                                "type": "input_file",
                                "file_data": url,
                                "encoded_bytes": bytes,
                            });
                            if let Some(filename) = filename {
                                item["filename"] = json!(filename);
                            }
                            if let Some(detail) = detail {
                                item["detail"] = json!(detail);
                            }
                            item
                        }
                        _ => json!(item),
                    })
                    .collect();
                Self {
                    result: EventBody::Content(items),
                    structured_result: event_value(structured, provider_only),
                }
            }
        }
    }
}

#[must_use]
pub fn event_structured_result<'a>(text: Option<&str>, structured: &'a Value) -> Cow<'a, Value> {
    if let Some(text) = text.filter(|text| text.len() > RESULT_BYTES) {
        if structured.as_str() == Some(text) {
            return Cow::Borrowed(&Value::Null);
        }
        if let Some(fields) = structured.as_object() {
            let duplicate = |key: &str, field: &Value| {
                matches!(key, "output" | "stdout" | "stderr")
                    && field.as_str().is_some_and(|body| {
                        body.len() > RESULT_BYTES
                            && text.contains(body.strip_suffix('\n').unwrap_or(body))
                    })
            };
            if fields.iter().any(|(key, value)| duplicate(key, value)) {
                return Cow::Owned(Value::Object(
                    fields
                        .iter()
                        .filter(|(key, value)| !duplicate(key, value))
                        .map(|(key, value)| (key.clone(), event_value(value, false).into_owned()))
                        .collect(),
                ));
            }
        }
    }
    event_value(structured, false)
}

#[must_use]
pub fn opaque(text: &str) -> Value {
    json!({"type": "encrypted_content", "byte_len": text.len()})
}

fn split_image(url: &str) -> Option<(&str, &str)> {
    if !url.get(..5)?.eq_ignore_ascii_case("data:") {
        return None;
    }
    let marker = url
        .as_bytes()
        .windows(8)
        .position(|window| window.eq_ignore_ascii_case(b";base64,"))?;
    Some((&url[..marker], &url[marker + 8..]))
}

fn image_preview(url: &str, provider_only: bool) -> Option<(String, usize)> {
    let (prefix, data) = split_image(url)?;
    let bytes = data.len();
    if !provider_only && bytes <= 256 {
        return None;
    }
    Some((
        format!("{prefix};base64,[omitted base64: {bytes} bytes]"),
        bytes,
    ))
}

fn data_url_preview(url: &str) -> Option<(String, usize)> {
    let (prefix, data) = split_image(url)?;
    let bytes = data.len();
    Some((
        format!("{prefix};base64,[omitted base64: {bytes} bytes]"),
        bytes,
    ))
}

#[doc(hidden)]
pub fn mask_event_images<'a>(
    tool: &str,
    metadata: Option<&Value>,
    mut images: impl Iterator<Item = &'a str>,
) -> bool {
    if metadata.is_some_and(provider_media) {
        return true;
    }
    if tool != "python" {
        return false;
    }
    let direct = metadata
        .and_then(|meta| meta["_nanocode_code"]["calls"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|call| call["output"].as_array())
        .flatten()
        .filter(|part| part["type"] == "input_image")
        .filter_map(|part| Some(split_image(part["image_url"].as_str()?)?.1))
        .collect::<std::collections::HashSet<_>>();
    images.any(|data| !direct.contains(data))
}

#[must_use]
pub fn provider_media(metadata: &Value) -> bool {
    metadata["mcp_server"].is_string()
        || metadata["_nanocode_code"]["calls"]
            .as_array()
            .is_some_and(|calls| {
                calls
                    .iter()
                    .any(|call| call["metadata"]["mcp_server"].is_string())
            })
}

#[must_use]
pub fn event_value(value: &Value, provider_only: bool) -> Cow<'_, Value> {
    let mut result = Cow::Borrowed(value);
    match value {
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                if let Cow::Owned(projected) = event_value(item, provider_only) {
                    result.to_mut()[index] = projected;
                }
            }
        }
        Value::Object(fields) => {
            if let Some(text) = value["encrypted_content"].as_str() {
                if value["type"] == "encrypted_content" {
                    return Cow::Owned(opaque(text));
                }
                result.to_mut()["encrypted_content"] = opaque(text);
            }
            if value["type"] == "base64"
                && let Some(data) = value["data"].as_str()
                && (provider_only || data.len() > 256)
            {
                result.to_mut()["data"] = json!(format!("[omitted base64: {} bytes]", data.len()));
                result.to_mut()["encoded_bytes"] = json!(data.len());
            }
            if let Some((url, bytes)) = value["image_url"]
                .as_str()
                .and_then(|url| image_preview(url, provider_only))
            {
                result.to_mut()["image_url"] = Value::String(url);
                result.to_mut()["encoded_bytes"] = json!(bytes);
            }
            if let Some((url, bytes)) = value["audio_url"].as_str().and_then(data_url_preview) {
                result.to_mut()["audio_url"] = Value::String(url);
                result.to_mut()["encoded_bytes"] = json!(bytes);
            }
            if let Some((url, bytes)) = value["file_data"].as_str().and_then(data_url_preview) {
                result.to_mut()["file_data"] = Value::String(url);
                result.to_mut()["encoded_bytes"] = json!(bytes);
            }
            for (key, child) in fields {
                if let Cow::Owned(projected) = event_value(child, provider_only) {
                    result.to_mut()[key] = projected;
                }
            }
        }
        _ => {}
    }
    result
}

struct CountingWriter(usize);

impl std::io::Write for CountingWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 += bytes.len();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[must_use]
pub fn encoded_len(value: &Value) -> usize {
    match value {
        Value::Null => 0,
        Value::String(text) => text.len(),
        value => {
            let mut counter = CountingWriter(0);
            serde_json::to_writer(&mut counter, value).map_or(0, |()| counter.0)
        }
    }
}

#[must_use]
pub fn utf8_prefix(text: &str, bytes: usize) -> &str {
    &text[..text.floor_char_boundary(bytes)]
}

#[must_use]
pub fn image_reference(value: &Value) -> Value {
    let Value::Object(object) = value else {
        return Value::Null;
    };
    let reference: Map<String, Value> = ["image_url", "file_id"]
        .into_iter()
        .filter_map(|key| {
            object
                .get(key)
                .filter(|field| field.is_string())
                .map(|field| (key.to_owned(), field.clone()))
        })
        .collect();
    if reference.is_empty() {
        Value::Null
    } else {
        Value::Object(reference)
    }
}

#[must_use]
pub fn shortened(input: &Value) -> Option<(Value, usize)> {
    fn lengths(value: &Value, found: &mut Vec<usize>) {
        match value {
            Value::String(text) => found.push(text.len()),
            Value::Array(items) => items.iter().for_each(|item| lengths(item, found)),
            Value::Object(fields) => fields.values().for_each(|item| lengths(item, found)),
            _ => {}
        }
    }
    fn cut(value: &Value, cap: usize) -> Value {
        match value {
            Value::String(text) => Value::String(utf8_prefix(text, cap).to_owned()),
            Value::Array(items) => Value::Array(items.iter().map(|item| cut(item, cap)).collect()),
            Value::Object(fields) => Value::Object(
                fields
                    .iter()
                    .map(|(key, item)| (key.clone(), cut(item, cap)))
                    .collect(),
            ),
            value => value.clone(),
        }
    }
    let size = encoded_len(input);
    if size <= RESULT_BYTES {
        return None;
    }
    let mut found = Vec::new();
    lengths(input, &mut found);
    let Some(mut left) = PREVIEW_BYTES.checked_sub(size - found.iter().sum::<usize>()) else {
        return Some((Value::Null, size));
    };
    found.sort_unstable();
    let mut cap = usize::MAX;
    for (index, length) in found.iter().enumerate() {
        let remaining = found.len() - index;
        if length * remaining > left {
            cap = left / remaining;
            break;
        }
        left -= length;
    }
    Some((cut(input, cap), size))
}
