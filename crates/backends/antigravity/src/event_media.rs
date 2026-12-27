use nanocode_durability::BlobUrl;
use nanocode_tool_host::contract::{ToolOutputBody, ToolOutputContent};
use nanocode_types::preview::EventBody;
use serde_json::{Map, Value};

pub(crate) const EVENT_INLINE_BYTES: usize = 256;

#[must_use]
pub(crate) fn redacted_data_url(mime_type: &str, encoded_bytes: usize) -> String {
    format!("data:{mime_type};base64,[omitted base64: {encoded_bytes} bytes]")
}

fn redacted_placeholder(encoded_bytes: usize) -> String {
    format!("[omitted base64: {encoded_bytes} bytes]")
}

fn redact_base64_data_url(url: &str) -> Option<(String, usize)> {
    let rest = url
        .split_at_checked(5)
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("data:"))
        .map(|(_, rest)| rest)?;
    let (header, data) = rest.split_once(',')?;
    let data_len = data.len();
    if data_len <= EVENT_INLINE_BYTES {
        return None;
    }
    let mut params = header.split(';');
    let media_type = params.next()?.trim();
    if !params.any(|param| param.trim().eq_ignore_ascii_case("base64")) {
        return None;
    }
    Some((redacted_data_url(media_type, data_len), data_len))
}

pub(crate) fn redact_body(result: &mut EventBody<'_>, body: &ToolOutputBody) {
    let (EventBody::Content(projected), ToolOutputBody::Content(items)) = (result, body) else {
        return;
    };
    for (event, item) in projected.iter_mut().zip(items) {
        let (field, url) = match item {
            ToolOutputContent::InputImage { image_url, .. } => ("image_url", image_url),
            ToolOutputContent::InputFile { file_data, .. } => ("file_data", file_data),
            ToolOutputContent::InputAudio { audio_url, .. } => ("audio_url", audio_url),
            _ => continue,
        };
        if let Some((redacted, bytes)) = redact_base64_data_url(url) {
            event[field] = Value::String(redacted);
            event["encoded_bytes"] = Value::from(bytes);
        }
    }
}

enum RedactFrame<'a> {
    Array {
        items: std::slice::Iter<'a, Value>,
        built: Vec<Value>,
    },
    Object {
        source: &'a Map<String, Value>,
        entries: serde_json::map::Iter<'a>,
        built: Map<String, Value>,
        pending_key: Option<&'a str>,
        encoded_bytes: Option<usize>,
    },
}

fn enter_value<'a>(value: &'a Value, stack: &mut Vec<RedactFrame<'a>>) -> Option<Value> {
    match value {
        Value::Array(items) => {
            stack.push(RedactFrame::Array {
                items: items.iter(),
                built: Vec::with_capacity(items.len()),
            });
            None
        }
        Value::Object(map) => {
            stack.push(RedactFrame::Object {
                source: map,
                entries: map.iter(),
                built: Map::with_capacity(map.len()),
                pending_key: None,
                encoded_bytes: None,
            });
            None
        }
        other => Some(other.clone()),
    }
}

fn carries_media_url(output: &ToolOutputBody, candidate: &str) -> bool {
    let ToolOutputBody::Content(items) = output else {
        return false;
    };
    items.iter().any(|item| match item {
        ToolOutputContent::InputImage { image_url, .. } => image_url == candidate,
        ToolOutputContent::InputFile { file_data, .. } => file_data == candidate,
        ToolOutputContent::InputAudio { audio_url, .. } => audio_url == candidate,
        _ => false,
    })
}

fn redacted_entry(
    source: &Map<String, Value>,
    key: &str,
    value: &Value,
    output: &ToolOutputBody,
) -> Option<(String, usize)> {
    let text = value.as_str()?;
    let kind = source.get("type").and_then(Value::as_str);
    match key {
        "image_url" | "file_data" | "audio_url" => redact_base64_data_url(text),
        "text" if kind == Some("text") => {
            redact_base64_data_url(text).filter(|_| carries_media_url(output, text))
        }
        "data"
            if matches!(kind, Some("image" | "audio"))
                && ["mimeType", "mime_type"]
                    .iter()
                    .any(|name| source.get(*name).is_some_and(Value::is_string))
                && text.len() > EVENT_INLINE_BYTES
                && !BlobUrl::is_blob_url(text) =>
        {
            Some((redacted_placeholder(text.len()), text.len()))
        }
        _ => None,
    }
}

#[must_use]
pub(crate) fn redacted_value(root: &Value, output: &ToolOutputBody) -> Value {
    let mut stack = Vec::new();
    let mut current = enter_value(root, &mut stack);
    loop {
        if let Some(value) = current.take() {
            match stack.last_mut() {
                None => return value,
                Some(RedactFrame::Array { built, .. }) => built.push(value),
                Some(RedactFrame::Object {
                    built, pending_key, ..
                }) => {
                    if let Some(key) = pending_key.take() {
                        built.insert(key.to_owned(), value);
                    }
                }
            }
        }
        match stack.last_mut() {
            None => unreachable!("stack cannot be empty without a finished value"),
            Some(RedactFrame::Array { items, .. }) => {
                if let Some(next) = items.next() {
                    current = enter_value(next, &mut stack);
                } else if let Some(RedactFrame::Array { built, .. }) = stack.pop() {
                    current = Some(Value::Array(built));
                }
            }
            Some(RedactFrame::Object {
                source,
                entries,
                built,
                pending_key,
                encoded_bytes,
            }) => {
                let mut next_child = None;
                for (key, value) in entries.by_ref() {
                    if let Some((redacted, bytes)) = redacted_entry(source, key, value, output) {
                        built.insert(key.clone(), Value::String(redacted));
                        *encoded_bytes = (*encoded_bytes).or(Some(bytes));
                    } else {
                        *pending_key = Some(key.as_str());
                        next_child = Some(value);
                        break;
                    }
                }
                if let Some(child) = next_child {
                    current = enter_value(child, &mut stack);
                } else if let Some(RedactFrame::Object {
                    source,
                    mut built,
                    encoded_bytes,
                    ..
                }) = stack.pop()
                {
                    if let Some(bytes) = encoded_bytes
                        && !source.contains_key("encoded_bytes")
                    {
                        built.insert("encoded_bytes".to_owned(), Value::from(bytes));
                    }
                    current = Some(Value::Object(built));
                }
            }
        }
    }
}
