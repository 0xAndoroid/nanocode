use nanocode_digest::Sha256;
use nanocode_model_wire::types::ProviderKind;
use serde::Serialize;
use serde_json::ser::PrettyFormatter;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) const HEAD: &str = "{\n \"items\": [\n  ";
pub(crate) const SEPARATOR: &str = ",\n  ";
pub(crate) const TAIL: &str = "\n ]\n}\n";
const ITEM_INDENT: &str = "\n  ";
const IMAGE_PREFIX: &str = "freehand-image:";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Image {
    pub(crate) mime: String,
    pub(crate) data: String,
}

enum Reference {
    Inline(Image),
    Pointer(String),
}

fn text_of(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

fn data_url(url: &str) -> Reference {
    match url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(";base64,"))
    {
        Some((mime, data)) => Reference::Inline(Image {
            mime: mime.to_owned(),
            data: data.to_owned(),
        }),
        None => Reference::Pointer(url.to_owned()),
    }
}

fn reference(protocol: ProviderKind, block: &Value) -> Option<Reference> {
    match protocol {
        ProviderKind::OpenAi => (text_of(block.get("type")) == Some("input_image"))
            .then(|| text_of(block.get("image_url")).or_else(|| text_of(block.get("path"))))
            .flatten()
            .map(data_url),
        ProviderKind::Anthropic => {
            if text_of(block.get("type")) != Some("image") {
                return None;
            }
            let source = block.get("source");
            let part = |key: &str| text_of(source.and_then(|source| source.get(key)));
            match (part("media_type"), part("data")) {
                (Some(mime), Some(data)) => Some(Reference::Inline(Image {
                    mime: mime.to_owned(),
                    data: data.to_owned(),
                })),
                _ => part("url")
                    .or_else(|| text_of(block.get("path")))
                    .map(data_url),
            }
        }
        ProviderKind::Google => {
            let inline = block.get("inlineData")?;
            let data = text_of(inline.get("data"))?;
            if data.starts_with(IMAGE_PREFIX) || data.starts_with('/') {
                return Some(Reference::Pointer(data.to_owned()));
            }
            Some(Reference::Inline(Image {
                mime: text_of(inline.get("mimeType"))?.to_owned(),
                data: data.to_owned(),
            }))
        }
    }
}

fn set_pointer(protocol: ProviderKind, block: &mut Value, pointer: &str) {
    match protocol {
        ProviderKind::OpenAi => block["image_url"] = json!(pointer),
        ProviderKind::Anthropic => block["source"] = json!({ "type": "url", "url": pointer }),
        ProviderKind::Google => block["inlineData"]["data"] = json!(pointer),
    }
}

fn set_image(protocol: ProviderKind, block: &mut Value, image: &Image) {
    let Image { mime, data } = image;
    match protocol {
        ProviderKind::OpenAi => {
            block["image_url"] = json!(format!("data:{mime};base64,{data}"));
        }
        ProviderKind::Anthropic => {
            block["source"] = json!({ "type": "base64", "media_type": mime, "data": data });
        }
        ProviderKind::Google => {
            block["inlineData"] = json!({ "mimeType": mime, "data": data });
        }
    }
    if let Some(block) = block.as_object_mut() {
        block.remove("path");
    }
}

pub(crate) fn unsent_image(protocol: ProviderKind, reason: &str) -> Value {
    let text = format!("[harness] image not sent: {reason}");
    match protocol {
        ProviderKind::OpenAi => json!({ "type": "input_text", "text": text }),
        ProviderKind::Anthropic => json!({ "type": "text", "text": text }),
        ProviderKind::Google => json!({ "text": text }),
    }
}

fn user_blocks(protocol: ProviderKind, item: &mut Value) -> Option<&mut Vec<Value>> {
    if text_of(item.get("role")) != Some("user") {
        return None;
    }
    let key = match protocol {
        ProviderKind::Google => "parts",
        ProviderKind::Anthropic | ProviderKind::OpenAi => "content",
    };
    item.get_mut(key).and_then(Value::as_array_mut)
}

pub(crate) fn pointer_of(image: &Image) -> String {
    let digest = Sha256::digest(image.data.as_bytes());
    let mut pointer = String::with_capacity(IMAGE_PREFIX.len() + digest.len() * 2);
    pointer.push_str(IMAGE_PREFIX);
    for byte in digest {
        pointer.push_str(&format!("{byte:02x}"));
    }
    pointer
}

pub(crate) fn images(protocol: ProviderKind, items: &[Value]) -> BTreeMap<String, Image> {
    let mut found = BTreeMap::new();
    for item in items {
        let mut item = item.clone();
        for block in user_blocks(protocol, &mut item).into_iter().flatten() {
            if let Some(Reference::Inline(image)) = reference(protocol, block) {
                found.insert(pointer_of(&image), image);
            }
        }
    }
    found
}

pub(crate) fn pointers(protocol: ProviderKind, items: &mut [Value]) -> Vec<String> {
    let mut found = Vec::new();
    for item in items {
        for block in user_blocks(protocol, item).into_iter().flatten() {
            if let Some(Reference::Pointer(pointer)) = reference(protocol, block)
                && !pointer.starts_with("https://")
                && !pointer.starts_with("http://")
            {
                found.push(pointer);
            }
        }
    }
    found
}

pub(crate) fn hydrate(
    protocol: ProviderKind,
    items: &mut [Value],
    images: &BTreeMap<String, Result<Image, String>>,
) {
    for item in items {
        for block in user_blocks(protocol, item).into_iter().flatten() {
            let Some(Reference::Pointer(pointer)) = reference(protocol, block) else {
                continue;
            };
            match images.get(&pointer) {
                Some(Ok(image)) => set_image(protocol, block, image),
                Some(Err(reason)) => *block = unsent_image(protocol, reason),
                None => {}
            }
        }
    }
}

fn rendered(protocol: ProviderKind, item: &Value) -> String {
    let mut item = item.clone();
    for block in user_blocks(protocol, &mut item).into_iter().flatten() {
        if let Some(Reference::Inline(image)) = reference(protocol, block) {
            set_pointer(protocol, block, &pointer_of(&image));
        }
    }
    let mut out = Vec::new();
    let mut serializer =
        serde_json::Serializer::with_formatter(&mut out, PrettyFormatter::with_indent(b" "));
    item.serialize(&mut serializer)
        .expect("a JSON value serializes into memory");
    String::from_utf8(out)
        .expect("serialized JSON is UTF-8")
        .replace('\n', ITEM_INDENT)
}

pub(crate) fn render_items(protocol: ProviderKind, items: &[Value]) -> String {
    items
        .iter()
        .map(|item| rendered(protocol, item))
        .collect::<Vec<_>>()
        .join(SEPARATOR)
}

pub(crate) fn parse(bytes: &[u8]) -> Result<Vec<Value>, String> {
    let value: Value = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
    let items = match value {
        Value::Object(mut object) => object.remove("items"),
        other => Some(other),
    };
    match items {
        Some(Value::Array(items)) if items.iter().all(Value::is_object) => Ok(items),
        _ => Err("expected {\"items\": [ {...}, ... ]}".to_owned()),
    }
}

pub(crate) struct Adopted {
    pub(crate) items: Vec<Value>,
    pub(crate) kept: usize,
}

pub(crate) fn adopt(
    protocol: ProviderKind,
    current: &[Value],
    tail_start: usize,
    on_disk: usize,
    edited: Vec<Value>,
) -> Adopted {
    let appended = edited
        .get(on_disk..)
        .filter(|_| on_disk > 0 && current.get(..on_disk) == edited.get(..on_disk));
    if let Some(appended) = appended
        && appended.iter().all(|item| is_user_message(protocol, item))
    {
        let mut items = current.to_vec();
        items.extend_from_slice(appended);
        return Adopted { items, kept: 0 };
    }
    let tail: Vec<Value> = current
        .get(tail_start..)
        .unwrap_or_default()
        .iter()
        .filter(|item| !edited.contains(item))
        .cloned()
        .collect();
    let kept = tail.len();
    let mut items = edited;
    items.extend(tail);
    Adopted { items, kept }
}

fn is_user_message(protocol: ProviderKind, item: &Value) -> bool {
    let mut item = item.clone();
    user_blocks(protocol, &mut item).is_some_and(|blocks| {
        blocks.iter().all(|block| {
            text_of(block.get("type")) != Some("tool_result")
                && block.get("functionResponse").is_none()
        })
    })
}

pub(crate) fn mime_of(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Some("image/webp")
    } else {
        None
    }
}
