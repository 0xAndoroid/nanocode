use std::collections::HashMap;

use crate::durability_rt::{BlobUrl, agent_store_error, base64_data_url};
use crate::{
    ContentBlock, ToolResultContent, WireMessage,
    prompt::{IMAGE_UNPROCESSABLE, IMAGE_URL_UNSUPPORTED, ImageResolution, prepare_base64},
};
use nanocode_agent_core::NanocodeError;
use nanocode_sync::Atom;
use nanocode_tool_host::image::{ImageHistory, ImageWindow};
use serde_json::{Value, json};

use super::history::{History, HistoryMessage};

pub(super) async fn prepare_tool_images(
    content: &mut ToolResultContent,
    resolution: ImageResolution,
    images: &ImageHistory,
) -> Result<(), NanocodeError> {
    prepare_tool_images_tracking(content, resolution, images, None).await
}

pub(super) async fn prepare_tool_images_tracking(
    content: &mut ToolResultContent,
    resolution: ImageResolution,
    images: &ImageHistory,
    blob_sizes: Option<&Atom<HashMap<String, usize>>>,
) -> Result<(), NanocodeError> {
    let blocks = match content {
        ToolResultContent::Text(text) => {
            nanocode_image::omit_image_data_from_text(text);
            return Ok(());
        }
        ToolResultContent::Blocks(blocks) => blocks,
    };
    for block in blocks {
        if block["type"] != "image" {
            if let Some(Value::String(text)) = block.get_mut("text") {
                nanocode_image::omit_image_data_from_text(text);
            }
            continue;
        }
        match block["source"]["type"].as_str() {
            Some("url") if is_blob(&block["source"]) => {
                if images.is_inlined() {
                    let url = block["source"]["url"].as_str().unwrap_or_default();
                    let inlined = images.inline(url).await.map_err(agent_store_error)?;
                    match inlined.as_deref().and_then(base64_data_url) {
                        Some((media_type, data)) => {
                            block["source"] = json!({
                                "type": "base64",
                                "media_type": media_type,
                                "data": data,
                            });
                        }
                        None => {
                            let mut text = json!({"type": "text", "text": IMAGE_UNPROCESSABLE});
                            if let Some(control) = block.get("cache_control") {
                                text["cache_control"] = control.clone();
                            }
                            *block = text;
                        }
                    }
                }
            }
            Some("url") => *block = json!({"type": "text", "text": IMAGE_URL_UNSUPPORTED}),
            Some("base64") => {
                let data = match block["source"]["data"].take() {
                    Value::String(data) => data,
                    _ => String::new(),
                };
                match prepare_base64(&data, resolution).await {
                    Ok((data, media_type)) => {
                        let url = format!("data:{media_type};base64,{data}");
                        block["source"] = match images
                            .store(&url)
                            .await
                            .map_err(agent_store_error)?
                        {
                            Some(blob) => {
                                if let Some(sizes) = blob_sizes {
                                    sizes.update(|map| {
                                        map.insert(blob.clone(), data.len());
                                    });
                                }
                                json!({"type": "url", "url": blob})
                            }
                            None => {
                                json!({"type": "base64", "media_type": media_type, "data": data})
                            }
                        };
                    }
                    Err(omission) => *block = json!({"type": "text", "text": omission}),
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn is_blob(source: &Value) -> bool {
    source["url"].as_str().is_some_and(BlobUrl::is_blob_url)
}

fn reference(source: &Value) -> String {
    match source["type"].as_str() {
        Some("base64") => format!("data:{}", source["media_type"].as_str().unwrap_or("image")),
        Some("url") => source["url"].as_str().unwrap_or_default().to_owned(),
        Some("file") => source["file_id"].as_str().unwrap_or_default().to_owned(),
        _ => source.to_string(),
    }
}

pub(super) fn message_images(message: &crate::Message) -> usize {
    image_sources(message).count()
}

fn image_total(message: &HistoryMessage) -> usize {
    if !message.mentions("image") {
        return 0;
    }
    image_sources(&message.view()).count()
}

fn image_source_bytes(source: &Value, blob_sizes: Option<&HashMap<String, usize>>) -> usize {
    match source["type"].as_str() {
        Some("base64") => source["data"].as_str().map_or(0, str::len),
        Some("url") => {
            let url = source["url"].as_str().unwrap_or_default();
            if !crate::sim::mutated(crate::sim::Mutation::BlobImageSizeUsesUrlLen)
                && BlobUrl::is_blob_url(url)
                && let Some(size) = blob_sizes.and_then(|sizes| sizes.get(url)).copied()
            {
                return size;
            }
            url.len()
        }
        _ => 0,
    }
}

fn message_image_sizes(
    message: &HistoryMessage,
    blob_sizes: Option<&HashMap<String, usize>>,
) -> Vec<usize> {
    image_sources(&message.view())
        .map(|source| image_source_bytes(source, blob_sizes))
        .collect()
}

pub(super) async fn hydrate_blob_sizes(
    images: &ImageHistory,
    messages: &[HistoryMessage],
    blob_sizes: &Atom<HashMap<String, usize>>,
) -> Result<(), NanocodeError> {
    if crate::sim::mutated(crate::sim::Mutation::BlobImageSizeUsesUrlLen) {
        return Ok(());
    }
    let missing = {
        let views = messages
            .iter()
            .filter(|message| message.image_count(image_total) > 0)
            .map(HistoryMessage::view)
            .collect::<Vec<_>>();
        blob_sizes.read(|known| {
            let mut missing = Vec::new();
            for view in &views {
                for source in image_sources(view) {
                    if let Some(url) = source["url"].as_str().filter(|_| is_blob(source))
                        && !known.contains_key(url)
                        && !missing.iter().any(|existing| existing == url)
                    {
                        missing.push(url.to_owned());
                    }
                }
            }
            missing
        })
    };
    if missing.is_empty() {
        return Ok(());
    }
    let mut resolved = Vec::with_capacity(missing.len());
    for url in missing {
        let inlined = images.inline(&url).await.map_err(agent_store_error)?;
        if let Some((_, data)) = inlined.as_deref().and_then(base64_data_url) {
            resolved.push((url, data.len()));
        }
    }
    if !resolved.is_empty() {
        blob_sizes.update(|known| {
            for (url, size) in &resolved {
                known.insert(url.clone(), *size);
            }
        });
    }
    Ok(())
}

const fn tool_blocks(block: &ContentBlock) -> &[Value] {
    match block {
        ContentBlock::ToolResult {
            content: ToolResultContent::Blocks(blocks),
            ..
        } => blocks.as_slice(),
        _ => &[],
    }
}

pub(super) fn unread_tool_image(messages: &[HistoryMessage]) -> bool {
    if crate::sim::mutated(crate::sim::Mutation::CompactUnreadToolImage) {
        return false;
    }
    messages
        .iter()
        .rev()
        .take_while(|msg| msg.role() != crate::Role::Assistant)
        .any(|msg| {
            if msg.role() != crate::Role::User || !msg.mentions("image") {
                return false;
            }
            msg.any_block(|block| {
                tool_blocks(block)
                    .iter()
                    .any(|item| item["type"] == "image")
            })
        })
}

pub(crate) fn may_have_media(words: u32) -> bool {
    words & super::history::word_bits(&["image", "document"]) != 0
}

const PDF_TEXT_TOKENS_PER_PAGE: u64 = 3000;
const PDF_MAX_PAGES: u64 = 600;
const READ_WHOLE_PDF_PAGES: u64 = 10;

fn pdf_pages(data: &[u8]) -> Option<u64> {
    use memchr::memmem;
    data.split(|byte| *byte == b'>')
        .filter_map(|part| {
            let dict = &part[memmem::rfind(part, b"<<")? + 2..];
            let page_type = &dict[memmem::find(dict, b"/Type")? + b"/Type".len()..];
            if !page_type.trim_ascii_start().starts_with(b"/Pages") {
                return None;
            }
            let field = &dict[memmem::find(dict, b"/Count")? + b"/Count".len()..];
            let digits = field
                .trim_ascii_start()
                .split(|b| !b.is_ascii_digit())
                .next()?;
            let pages = std::str::from_utf8(digits).ok()?.parse::<u64>().ok()?;
            (1..=PDF_MAX_PAGES).contains(&pages).then_some(pages)
        })
        .max()
}

fn visual_payload<'a>(model: &str, source: &'a Value, document: bool) -> Option<(&'a str, u64)> {
    let payload = match source["type"].as_str()? {
        "base64" => source["data"].as_str()?,
        "url" => source["url"].as_str()?,
        "file" => source["file_id"].as_str()?,
        _ => return None,
    };
    let tokens = if document {
        let pages = (source["type"] == "base64")
            .then(|| nanocode_sys::base64::STANDARD.decode(payload).ok())
            .flatten()
            .as_deref()
            .and_then(pdf_pages)
            .unwrap_or(READ_WHOLE_PDF_PAGES);
        pages * (PDF_TEXT_TOKENS_PER_PAGE + u64::from(ImageResolution::STANDARD_TOKENS))
    } else {
        u64::from(ImageResolution::of(model).max_tokens)
    };
    Some((payload, tokens))
}

pub(super) fn prompt_tokens(model: &str, block: &ContentBlock) -> Option<u64> {
    match block {
        ContentBlock::Text { text, .. } => Some(super::estimate_text_tokens(text)),
        ContentBlock::Document { source, .. } if source["type"] == "text" => {
            source["data"].as_str().map(super::estimate_text_tokens)
        }
        ContentBlock::Image { source, .. } | ContentBlock::Document { source, .. } => {
            let (data, tokens) = visual_payload(
                model,
                source,
                matches!(block, ContentBlock::Document { .. }),
            )?;
            Some(if crate::sim::mutated(crate::sim::Mutation::MediaAsText) {
                super::estimate_text_tokens(data)
            } else {
                tokens
            })
        }
        _ => None,
    }
}

pub(crate) fn media_units(
    model: &str,
    message: &crate::Message,
    mut units: u64,
    elide_tool_images: bool,
) -> u64 {
    if crate::sim::mutated(crate::sim::Mutation::MediaAsText) {
        return units;
    }
    let elide = elide_tool_images
        && !crate::sim::mutated(crate::sim::Mutation::ImageElisionCountsElidedMedia);
    for block in &message.content {
        let direct = match block {
            ContentBlock::Image { source, .. } => Some((source, false, false)),
            ContentBlock::Document { source, .. } => Some((source, true, false)),
            _ => None,
        };
        let nested = tool_blocks(block)
            .iter()
            .filter_map(|item| match item["type"].as_str()? {
                "image" => Some((&item["source"], false, elide)),
                "document" => Some((&item["source"], true, false)),
                _ => None,
            });
        for (source, document, elided) in direct.into_iter().chain(nested) {
            if let Some((payload, tokens)) = visual_payload(model, source, document) {
                units = units.saturating_sub(super::utf16_units(payload.as_bytes()) as u64);
                if !elided {
                    units = units.saturating_add(4 * tokens);
                }
            }
        }
    }
    units
}

pub(crate) fn has_tool_result_image(message: &crate::Message) -> bool {
    message.role == crate::Role::User
        && message.content.iter().any(|block| {
            tool_blocks(block)
                .iter()
                .any(|item| item["type"] == "image")
        })
}

#[derive(Clone, Debug)]
pub(super) struct ElidedMessage {
    pub(super) stored_index: usize,
    pub(super) message_id: u64,
    pub(super) placeholders: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct StoredElision {
    pub(super) policy: super::request::ImageElision,
    pub(super) finished_end: usize,
    pub(super) floor: Option<u64>,
    pub(super) elided: Vec<ElidedMessage>,
}

enum OwnedToolImageSource {
    Path(String),
    Tool(String),
}

impl OwnedToolImageSource {
    fn as_ref(&self) -> nanocode_image::ToolImageSource<'_> {
        match self {
            Self::Path(path) => nanocode_image::ToolImageSource::Path(path),
            Self::Tool(name) => nanocode_image::ToolImageSource::Tool(name),
        }
    }
}

struct FoundToolImage {
    stored_index: usize,
    message_id: u64,
    source: OwnedToolImageSource,
    tool_use_id: String,
    memoized: bool,
}

fn paired_tool_source(
    stored: &[HistoryMessage],
    before_index: usize,
    tool_use_id: &str,
) -> OwnedToolImageSource {
    for message in stored[..before_index].iter().rev() {
        if message.role() != crate::Role::Assistant || !message.mentions("tool_use") {
            continue;
        }
        if let Some(ids) = message.stored_tool_uses()
            && !ids.iter().any(|id| id == tool_use_id)
        {
            continue;
        }
        assert!(
            !message.is_unloaded(),
            "the assistant owning an elided tool-result image is loaded before planning"
        );
        let view = message.view();
        for block in &view.content {
            let ContentBlock::ToolUse {
                id, name, input, ..
            } = block
            else {
                continue;
            };
            if id != tool_use_id {
                continue;
            }
            if name == "Read"
                && let Some(path) = input
                    .to_value()
                    .get("file_path")
                    .and_then(Value::as_str)
                    .filter(|path| !path.is_empty())
            {
                return OwnedToolImageSource::Path(path.to_owned());
            }
            return OwnedToolImageSource::Tool(name.clone());
        }
    }
    OwnedToolImageSource::Tool("tool".to_owned())
}

pub(super) fn history_has_tool_result_image(message: &HistoryMessage) -> bool {
    if message.role() != crate::Role::User
        || !message.mentions("image")
        || message.user_turn_start()
        || message.image_count(image_total) == 0
    {
        return false;
    }
    assert!(
        !message.is_unloaded(),
        "a message with images stays resident"
    );
    message.view().content.iter().any(|block| {
        matches!(
            block,
            ContentBlock::ToolResult {
                content: ToolResultContent::Blocks(blocks),
                ..
            } if blocks.iter().any(|item| item["type"] == "image")
        )
    })
}

pub(super) fn plan_elision_loads(
    policy: super::request::ImageElision,
    stored: &[HistoryMessage],
    memo: Option<&HashMap<u64, HistoryMessage>>,
) -> Vec<HistoryMessage> {
    let active = policy == super::request::ImageElision::FinishedTurns
        || crate::sim::mutated(crate::sim::Mutation::ImageElisionOffStillElides);
    if !active {
        return Vec::new();
    }
    if crate::sim::mutated(crate::sim::Mutation::ImageElisionPlanLoadsAll) {
        return stored
            .iter()
            .filter(|message| {
                message.is_unloaded()
                    && match message.role() {
                        crate::Role::Assistant => message.mentions("tool_use"),
                        crate::Role::User => {
                            !message.user_turn_start() && message.mentions("image")
                        }
                        crate::Role::System => false,
                    }
            })
            .cloned()
            .collect();
    }
    let include_user = crate::sim::mutated(crate::sim::Mutation::ImageElisionElidesUserImages);
    let finished_end = super::history::finished_turns_end(stored);
    let mut indices = Vec::new();
    for (stored_index, message) in stored[..finished_end].iter().enumerate() {
        if memo.is_some_and(|m| m.contains_key(&message.wire())) {
            continue;
        }
        if message.role() != crate::Role::User
            || !message.mentions("image")
            || (!include_user && message.user_turn_start())
            || message.image_count(image_total) == 0
        {
            continue;
        }
        assert!(
            !message.is_unloaded(),
            "a message with images stays resident"
        );
        let view = message.view();
        for block in &view.content {
            let ContentBlock::ToolResult {
                tool_use_id,
                content: ToolResultContent::Blocks(blocks),
                ..
            } = block
            else {
                continue;
            };
            if !blocks.iter().any(|item| item["type"] == "image") {
                continue;
            }
            for (cand_idx, cand) in stored[..stored_index].iter().enumerate().rev() {
                if cand.role() != crate::Role::Assistant || !cand.mentions("tool_use") {
                    continue;
                }
                if let Some(ids) = cand.stored_tool_uses() {
                    if ids.iter().any(|id| id == tool_use_id) {
                        if cand.is_unloaded() {
                            indices.push(cand_idx);
                        }
                        break;
                    }
                } else {
                    assert!(
                        !cand.is_unloaded(),
                        "an unloaded assistant carries stored_tool_uses"
                    );
                    if cand
                        .view()
                        .content
                        .iter()
                        .any(|b| matches!(b, ContentBlock::ToolUse { id, .. } if id == tool_use_id))
                    {
                        break;
                    }
                }
            }
        }
    }
    indices.sort_unstable();
    indices.dedup();
    indices.into_iter().map(|idx| stored[idx].clone()).collect()
}

fn collect_stored_tool_images(
    stored: &[HistoryMessage],
    finished_end: usize,
    memo: Option<&HashMap<u64, HistoryMessage>>,
) -> Vec<FoundToolImage> {
    let include_user = crate::sim::mutated(crate::sim::Mutation::ImageElisionElidesUserImages);
    let mut found = Vec::new();
    for (stored_index, message) in stored.iter().enumerate() {
        if message.role() != crate::Role::User
            || !message.mentions("image")
            || (!include_user && message.user_turn_start())
            || message.image_count(image_total) == 0
        {
            continue;
        }
        assert!(
            !message.is_unloaded(),
            "a message with images stays resident"
        );
        let message_id = message.wire();
        let in_finished = stored_index < finished_end;
        let is_memoized = in_finished && memo.is_some_and(|m| m.contains_key(&message_id));
        if !in_finished || is_memoized {
            let view = message.view();
            let has_image = view.content.iter().any(|block| match block {
                ContentBlock::ToolResult {
                    content: ToolResultContent::Blocks(blocks),
                    ..
                } => blocks.iter().any(|item| item["type"] == "image"),
                ContentBlock::Image { .. } if include_user => true,
                _ => false,
            });
            if has_image {
                found.push(FoundToolImage {
                    stored_index,
                    message_id,
                    source: OwnedToolImageSource::Tool(String::new()),
                    tool_use_id: String::new(),
                    memoized: is_memoized,
                });
            }
            continue;
        }
        let view = message.view();
        for block in &view.content {
            match block {
                ContentBlock::ToolResult {
                    tool_use_id,
                    content: ToolResultContent::Blocks(blocks),
                    ..
                } => {
                    let count = blocks.iter().filter(|item| item["type"] == "image").count();
                    if count == 0 {
                        continue;
                    }
                    let source = paired_tool_source(stored, stored_index, tool_use_id);
                    for _ in 0..count {
                        let source_copy = match &source {
                            OwnedToolImageSource::Path(path) => {
                                OwnedToolImageSource::Path(path.clone())
                            }
                            OwnedToolImageSource::Tool(name) => {
                                OwnedToolImageSource::Tool(name.clone())
                            }
                        };
                        found.push(FoundToolImage {
                            stored_index,
                            message_id,
                            source: source_copy,
                            tool_use_id: tool_use_id.clone(),
                            memoized: false,
                        });
                    }
                }
                ContentBlock::Image { .. } if include_user => {
                    found.push(FoundToolImage {
                        stored_index,
                        message_id,
                        source: OwnedToolImageSource::Tool("user".to_owned()),
                        tool_use_id: "user".to_owned(),
                        memoized: false,
                    });
                }
                _ => {}
            }
        }
    }
    found
}

pub(super) fn plan_stored_elision(
    policy: super::request::ImageElision,
    stored: &[HistoryMessage],
    memo: Option<&HashMap<u64, HistoryMessage>>,
) -> StoredElision {
    let active = policy == super::request::ImageElision::FinishedTurns
        || crate::sim::mutated(crate::sim::Mutation::ImageElisionOffStillElides);
    if !active {
        return StoredElision::default();
    }
    let messages: Vec<nanocode_image::ElisionMessage<u64>> = stored
        .iter()
        .map(|message| nanocode_image::ElisionMessage {
            id: message.wire(),
            kind: super::history::classify_message_for_elision(message),
        })
        .collect();
    let kinds: Vec<nanocode_image::ElisionMessageKind> =
        messages.iter().map(|message| message.kind).collect();
    let finished_end = nanocode_image::finished_turns_end(&kinds);
    let found = collect_stored_tool_images(stored, finished_end, memo);
    let images: Vec<nanocode_image::ToolImage<'_, u64>> = found
        .iter()
        .map(|image| nanocode_image::ToolImage {
            message_id: image.message_id,
            source: image.source.as_ref(),
            tool_use_id: &image.tool_use_id,
        })
        .collect();
    let mut plan = nanocode_image::plan_elision(&messages, &images);
    if crate::sim::mutated(crate::sim::Mutation::ImageElisionDropsFloor) {
        plan.floor = None;
    } else if crate::sim::mutated(crate::sim::Mutation::ImageElisionFloorStaysOnFinishedTurn) {
        let finished_only: Vec<_> = images
            .iter()
            .zip(&found)
            .filter(|(_, f)| f.stored_index < plan.finished_end)
            .map(|(img, _)| *img)
            .collect();
        if let Some(floor) = nanocode_image::plan_elision(&messages, &finished_only).floor {
            plan.floor = Some(floor);
        }
    } else if crate::sim::mutated(crate::sim::Mutation::ImageElisionFloorSingleTurnOnly)
        && plan.finished_end > 0
        && let Some(floor_id) = plan.floor
    {
        let last_turn_start = messages[..plan.finished_end]
            .iter()
            .rposition(|m| m.kind == nanocode_image::ElisionMessageKind::TurnStart)
            .unwrap_or(0);
        if stored
            .iter()
            .position(|m| m.wire() == floor_id)
            .is_some_and(|idx| idx < last_turn_start)
        {
            plan.floor = None;
        }
    }

    let mut elided: Vec<ElidedMessage> = Vec::new();
    for entry in plan.elided {
        let found_entry = &found[entry.image_index];
        let stored_index = found_entry.stored_index;
        if found_entry.memoized {
            if elided
                .last()
                .is_none_or(|last| last.message_id != entry.message_id)
            {
                elided.push(ElidedMessage {
                    stored_index,
                    message_id: entry.message_id,
                    placeholders: Vec::new(),
                });
            }
        } else if let Some(last) = elided
            .last_mut()
            .filter(|last| last.message_id == entry.message_id)
        {
            last.placeholders.push(entry.placeholder);
        } else {
            elided.push(ElidedMessage {
                stored_index,
                message_id: entry.message_id,
                placeholders: vec![entry.placeholder],
            });
        }
    }
    StoredElision {
        policy: super::request::ImageElision::FinishedTurns,
        finished_end: plan.finished_end,
        floor: plan.floor,
        elided,
    }
}

pub(super) fn elide_tool_result_images(
    message: &HistoryMessage,
    placeholders: &[String],
) -> HistoryMessage {
    let include_user = crate::sim::mutated(crate::sim::Mutation::ImageElisionElidesUserImages);
    let mut rewritten = message.clone();
    let mut next = placeholders.iter();
    for block in &mut rewritten.make_mut().content {
        match block {
            ContentBlock::ToolResult {
                content: ToolResultContent::Blocks(blocks),
                is_error,
                ..
            } => {
                for item in blocks.iter_mut().filter(|item| item["type"] == "image") {
                    if let Some(placeholder) = next.next() {
                        let mut text = json!({"type": "text", "text": placeholder});
                        if *is_error == Some(true)
                            && crate::sim::mutated(crate::sim::Mutation::ImageElisionClaimsSeen)
                        {
                            text["text"] = Value::String(
                                placeholder.replace("if you saw it then,", "you saw it then, so"),
                            );
                        }
                        if let Some(control) = item.get("cache_control") {
                            text["cache_control"] = control.clone();
                        }
                        *item = text;
                    }
                }
            }
            ContentBlock::Image { extra, .. } if include_user => {
                if let Some(placeholder) = next.next() {
                    *block = ContentBlock::Text {
                        text: placeholder.clone(),
                        extra: std::mem::take(extra),
                    };
                }
            }
            _ => {}
        }
    }
    crate::sim::record_elision_rewrite();
    rewritten
}

fn image_sources(message: &crate::Message) -> impl Iterator<Item = &Value> {
    message.content.iter().flat_map(|block| match block {
        ContentBlock::Image { source, .. } => vec![source],
        ContentBlock::ToolResult {
            content: ToolResultContent::Blocks(blocks),
            ..
        } => blocks
            .iter()
            .filter(|block| block["type"] == "image")
            .map(|block| &block["source"])
            .collect(),
        _ => Vec::new(),
    })
}

#[derive(Clone)]
enum Rewrite {
    Omit(String),
    Inline(Value),
}

fn rewrite(message: &mut HistoryMessage, mut replace: impl FnMut(&Value) -> Option<Rewrite>) {
    if message.image_count(image_total) == 0 {
        return;
    }
    let view = message.view();
    let replacements: Vec<_> = image_sources(&view).map(&mut replace).collect();
    drop(view);
    if replacements.iter().all(Option::is_none) {
        return;
    }
    let mut replacements = replacements.into_iter();
    for block in &mut message.make_mut().content {
        match block {
            ContentBlock::Image { source, extra } => match replacements.next().flatten() {
                Some(Rewrite::Omit(text)) => {
                    *block = ContentBlock::Text {
                        text,
                        extra: std::mem::take(extra),
                    };
                }
                Some(Rewrite::Inline(inline)) => *source = inline,
                None => {}
            },
            ContentBlock::ToolResult {
                content: ToolResultContent::Blocks(blocks),
                ..
            } => {
                for block in blocks.iter_mut().filter(|block| block["type"] == "image") {
                    match replacements.next().flatten() {
                        Some(Rewrite::Omit(text)) => {
                            let mut text = json!({"type": "text", "text": text});
                            if let Some(control) = block.get("cache_control") {
                                text["cache_control"] = control.clone();
                            }
                            *block = text;
                        }
                        Some(Rewrite::Inline(inline)) => block["source"] = inline,
                        None => {}
                    }
                }
            }
            _ => {}
        }
    }
}

pub(super) fn omit_images(messages: &mut [HistoryMessage]) -> bool {
    let mut omitted = false;
    for message in messages {
        rewrite(message, |_| {
            omitted = true;
            Some(Rewrite::Omit(
                "[image omitted after the provider rejected its data]".to_owned(),
            ))
        });
    }
    omitted
}

pub(super) fn omit_documents(messages: &mut [HistoryMessage]) -> bool {
    let mut omitted = false;
    for message in messages {
        let has_document = message.mentions("document")
            && message.any_block(|block| match block {
                ContentBlock::Document { .. } => true,
                ContentBlock::ToolResult {
                    content: ToolResultContent::Blocks(blocks),
                    ..
                } => blocks.iter().any(|block| block["type"] == "document"),
                _ => false,
            });
        if !has_document {
            continue;
        }
        omitted = true;
        for block in &mut message.make_mut().content {
            match block {
                ContentBlock::Document { extra, .. } => {
                    *block = ContentBlock::Text {
                        text: DOCUMENT_OMITTED.to_owned(),
                        extra: std::mem::take(extra),
                    };
                }
                ContentBlock::ToolResult {
                    content: ToolResultContent::Blocks(blocks),
                    ..
                } => {
                    for block in blocks
                        .iter_mut()
                        .filter(|block| block["type"] == "document")
                    {
                        let mut text = json!({"type": "text", "text": DOCUMENT_OMITTED});
                        if let Some(control) = block.get("cache_control") {
                            text["cache_control"] = control.clone();
                        }
                        *block = text;
                    }
                }
                _ => {}
            }
        }
    }
    omitted
}

const DOCUMENT_OMITTED: &str = "[document omitted after the provider returned an empty reply]";

#[doc(hidden)]
pub fn evict_images_for_sim(
    messages: Vec<nanocode_backend_claude_client::Message>,
) -> ([Option<usize>; 2], usize) {
    let history: History = messages.into_iter().map(HistoryMessage::from).collect();
    let (_, kept, total, _) = evict_images_cached(ImageWindow::WORKERS_AI, history, None);
    (kept, total)
}

#[doc(hidden)]
pub fn evict_images_counts_for_sim(
    messages: Vec<nanocode_backend_claude_client::Message>,
) -> ([Option<usize>; 2], usize, usize) {
    let history: History = messages.into_iter().map(HistoryMessage::from).collect();
    let (_, kept, total, evicted) = evict_images_cached(ImageWindow::WORKERS_AI, history, None);
    (kept, total, evicted)
}

fn image_rounds(holders: &[(usize, u32)], messages: &[HistoryMessage]) -> Vec<usize> {
    let mut rounds: Vec<usize> = Vec::new();
    let mut previous = 0;
    for &(holder, images) in holders {
        let images = images as usize;
        let answered = messages[previous..holder]
            .iter()
            .any(|message| message.role() == crate::Role::Assistant);
        match rounds.last_mut() {
            Some(round) if !answered => *round += images,
            _ => rounds.push(images),
        }
        previous = holder;
    }
    if crate::sim::mutated(crate::sim::Mutation::EvictUnseenImages) {
        return vec![1; rounds.iter().sum()];
    }
    rounds
}

pub(super) fn evict_images_cached(
    window: ImageWindow,
    messages: History,
    cache: Option<&crate::WireCache>,
) -> (History, [Option<usize>; 2], usize, usize) {
    evict_images_cached_with(window, messages, cache, None)
}

pub(super) fn evict_images_cached_with(
    window: ImageWindow,
    mut messages: History,
    cache: Option<&crate::WireCache>,
    blob_sizes: Option<&HashMap<String, usize>>,
) -> (History, [Option<usize>; 2], usize, usize) {
    let mut counted = cache
        .and_then(crate::WireCache::images_cache)
        .unwrap_or_default();
    let known = counted.known_stamped(&messages, Some(messages.wire_stamp()));
    counted.truncate(known);
    for message in &messages[known..] {
        if message.image_count(image_total) == 0 {
            counted.push_sizes(message.wire_id(), &[]);
        } else {
            let sizes = message_image_sizes(message, blob_sizes);
            counted.push_sizes(message.wire_id(), &sizes);
        }
    }
    debug_assert!(
        messages
            .iter()
            .enumerate()
            .all(|(index, message)| counted.count_at(index) == message.image_count(image_total)),
        "image cache diverged"
    );
    debug_assert_eq!(counted.sizes().len(), counted.total());
    let total = counted.total();
    if total == 0 {
        counted.set_stamp(Some(messages.wire_stamp()));
        if let Some(cache) = cache {
            cache.keep_images(counted);
        }
        return (messages, [None, None], 0, 0);
    }
    let sizes = counted.sizes();
    let rounds = image_rounds(counted.holders(), &messages);
    let evictions = window.evictions(sizes, rounds.iter().copied());
    let evicted = evictions.evicted();
    let earlier = window
        .evictions(sizes, rounds[..rounds.len() - 1].iter().copied())
        .evicted();
    let kept = [
        (earlier < evicted)
            .then(|| counted.holder(earlier))
            .flatten(),
        (evicted > 0).then(|| counted.holder(evicted)).flatten(),
    ];
    if evicted > 0 {
        let mut ordinal = 0;
        for message in &mut *messages {
            if ordinal >= evicted {
                break;
            }
            rewrite(message, |source| {
                let omitted = evictions.omitted(ordinal, &reference(source));
                ordinal += 1;
                omitted.map(Rewrite::Omit)
            });
        }
        counted.set_stamp(None);
    } else {
        counted.set_stamp(Some(messages.wire_stamp()));
    }

    if let Some(cache) = cache {
        cache.keep_images(counted);
    }
    (messages, kept, total, evicted)
}

pub(super) async fn inline_images(
    images: &ImageHistory,
    messages: &[HistoryMessage],
) -> Result<Option<Vec<HistoryMessage>>, NanocodeError> {
    let mut loaded = HashMap::new();
    let views = messages
        .iter()
        .filter(|message| message.image_count(image_total) > 0)
        .map(HistoryMessage::view)
        .collect::<Vec<_>>();
    let sources = views
        .iter()
        .flat_map(|message| image_sources(message))
        .cloned()
        .collect::<Vec<_>>();
    drop(views);
    for source in &sources {
        let Some(url) = source["url"].as_str().filter(|_| is_blob(source)) else {
            continue;
        };
        if loaded.contains_key(url) {
            continue;
        }
        let inlined = images.inline(url).await.map_err(agent_store_error)?;
        let replacement = match inlined.as_deref().and_then(base64_data_url) {
            Some((media_type, data)) => Rewrite::Inline(json!({
                "type": "base64",
                "media_type": media_type,
                "data": data,
            })),
            None => Rewrite::Omit(IMAGE_UNPROCESSABLE.to_owned()),
        };
        loaded.insert(url.to_owned(), replacement);
    }
    if loaded.is_empty() {
        return Ok(None);
    }
    let mut messages = messages.to_vec();
    for message in &mut messages {
        rewrite(message, |source| {
            source["url"]
                .as_str()
                .and_then(|url| loaded.get(url))
                .cloned()
        });
    }
    Ok(Some(messages))
}

#[doc(hidden)]
pub async fn check_missing_blob_for_sim() -> std::result::Result<(), String> {
    let images = ImageHistory::default().inlined();
    let missing = "nanocode-blob://missing-blob-id";
    let mut tool_content = ToolResultContent::Blocks(vec![json!({
        "type": "image",
        "source": {"type": "url", "url": missing}
    })]);
    prepare_tool_images(
        &mut tool_content,
        ImageResolution::of("claude-sonnet-4-6"),
        &images,
    )
    .await
    .map_err(|error| format!("prepare_tool_images failed: {error}"))?;
    let ToolResultContent::Blocks(blocks) = &tool_content else {
        return Err("expected tool result blocks".to_owned());
    };
    let block = blocks.first().ok_or("missing tool result block")?;
    if block["type"] != "text" || block["text"] != IMAGE_UNPROCESSABLE {
        return Err(format!(
            "expected IMAGE_UNPROCESSABLE text block, got {block}"
        ));
    }
    let message = HistoryMessage::folded(
        crate::Message::tool_results(vec![ContentBlock::Image {
            source: json!({"type": "url", "url": missing}),
            extra: Default::default(),
        }]),
        None,
    );
    let rewritten = inline_images(&images, &[message])
        .await
        .map_err(|error| format!("inline_images failed: {error}"))?
        .ok_or_else(|| "inline_images returned None for missing blob".to_owned())?;
    let view = rewritten[0].view();
    let message = view.message();
    let Some(ContentBlock::Text { text, .. }) = message.content.first() else {
        return Err("expected inline_images to emit Text block for missing blob".to_owned());
    };
    if text != IMAGE_UNPROCESSABLE {
        return Err(format!("expected IMAGE_UNPROCESSABLE, got {text}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Message, Role};

    #[test]
    fn omit_documents_replaces_document_blocks_once() {
        let mut message = Message::text(Role::User, "read this");
        message.content.push(ContentBlock::Document {
            source: json!({"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}),
            extra: Default::default(),
        });
        message.content.push(ContentBlock::ToolResult {
            tool_use_id: "toolu_1".to_owned(),
            content: ToolResultContent::Blocks(vec![
                json!({"type": "text", "text": "pdf"}),
                json!({"type": "document", "source": {"type": "url", "url": "data:application/pdf;base64,JVBERi0="}, "cache_control": {"type": "ephemeral"}}),
            ]),
            is_error: None,
            extra: Default::default(),
        });
        let mut messages = vec![HistoryMessage::from(message)];
        assert!(omit_documents(&mut messages));
        let text = serde_json::to_string(&messages[0]).unwrap();
        assert!(!text.contains("\"document\""), "{text}");
        assert_eq!(text.matches(DOCUMENT_OMITTED).count(), 2);
        assert!(text.contains("ephemeral"));
        assert!(!omit_documents(&mut messages));
    }

    fn base64_image_message(label: &str, base64_bytes: usize) -> HistoryMessage {
        let mut message = Message::text(Role::User, label);
        message.content.push(ContentBlock::ToolResult {
            tool_use_id: format!("toolu_{label}"),
            content: ToolResultContent::Blocks(vec![json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "A".repeat(base64_bytes),
                }
            })]),
            is_error: None,
            extra: Default::default(),
        });
        HistoryMessage::from(message)
    }

    #[test]
    fn evict_images_cached_preserves_cache_below_claude_byte_ceiling() {
        let cache = crate::WireCache::default();
        let one_mib = 1024 * 1024;
        let history: History = (0..10)
            .map(|i| base64_image_message(&format!("img_{i}"), one_mib))
            .collect();

        let (mut history, kept_10, total_10, evicted_10) =
            evict_images_cached(ImageWindow::CLAUDE, history, Some(&cache));
        let stamp_10 = history.wire_stamp();
        assert_eq!(total_10, 10);
        assert_eq!(evicted_10, 0);
        assert_eq!(kept_10, [None, None]);
        assert_eq!(history.len(), 10);

        let cached = cache.images_cache().expect("cache populated");
        assert_eq!(cached.stamp(), Some(stamp_10));
        assert_eq!(cached.sizes(), &vec![one_mib; 10]);
        cache.keep_images(cached);

        for i in 10..20 {
            history.push(base64_image_message(&format!("img_{i}"), one_mib));
        }
        let cached = cache.images_cache().expect("cache populated");
        assert_eq!(
            cached.known_stamped(&history, Some(history.wire_stamp())),
            10
        );
        cache.keep_images(cached);

        let (sent_20, kept_20, total_20, evicted_20) =
            evict_images_cached(ImageWindow::CLAUDE, history, Some(&cache));
        let stamp_20 = sent_20.wire_stamp();
        assert_eq!(total_20, 20);
        assert_eq!(evicted_20, 0);
        assert_eq!(kept_20, [None, None]);

        let cached = cache.images_cache().expect("cache populated");
        assert_eq!(cached.stamp(), Some(stamp_20));
        assert_eq!(cached.sizes().len(), 20);
        assert_eq!(cached.holder(0), Some(0));
        assert_eq!(cached.holder(19), Some(19));
    }

    #[test]
    fn evict_images_cached_batches_byte_evictions_and_preserves_cache_holders() {
        let cache = crate::WireCache::default();
        let one_mib = 1024 * 1024;
        let mut history = History::default();
        for i in 0..20 {
            history.push(HistoryMessage::from(Message::text(
                Role::Assistant,
                format!("step {i}"),
            )));
            history.push(base64_image_message(&format!("img_{i}"), one_mib));
        }

        let (_, kept_20, total_20, evicted_20) =
            evict_images_cached(ImageWindow::CLAUDE, history.clone(), Some(&cache));
        assert_eq!(total_20, 20);
        assert_eq!(evicted_20, 0);
        assert_eq!(kept_20, [None, None]);

        history.push(HistoryMessage::from(Message::text(
            Role::Assistant,
            "step 20",
        )));
        history.push(base64_image_message("img_20", one_mib));
        let (sent_21, kept_21, total_21, evicted_21) =
            evict_images_cached(ImageWindow::CLAUDE, history.clone(), Some(&cache));
        assert_eq!(total_21, 21);
        assert_eq!(evicted_21, 11);
        assert_eq!(kept_21, [Some(1), Some(23)]);

        for i in 0..11 {
            let encoded = serde_json::to_string(&sent_21[i * 2 + 1]).unwrap();
            assert!(
                encoded.contains("image omitted from this request"),
                "{encoded}"
            );
        }
        for i in 11..21 {
            let encoded = serde_json::to_string(&sent_21[i * 2 + 1]).unwrap();
            assert!(!encoded.contains("image omitted from this request"));
        }

        let cached = cache.images_cache().expect("cache populated");
        assert_eq!(cached.stamp(), None);
        assert_eq!(cached.holder(0), Some(1));
        assert_eq!(cached.holder(11), Some(23));
        cache.keep_images(cached);

        history.push(HistoryMessage::from(Message::text(
            Role::Assistant,
            "step 21",
        )));
        history.push(base64_image_message("img_21", one_mib));
        let (_, kept_22, total_22, evicted_22) =
            evict_images_cached(ImageWindow::CLAUDE, history, Some(&cache));
        assert_eq!(total_22, 22);
        assert_eq!(evicted_22, 11);
        assert_eq!(kept_22, [None, Some(23)]);

        let cached = cache.images_cache().expect("cache populated");
        assert_eq!(cached.stamp(), None);
        assert_eq!(cached.sizes().len(), 22);
        assert_eq!(cached.holder(11), Some(23));
    }

    #[test]
    fn a_batch_reaches_the_model_before_any_of_it_is_evicted() {
        let one_mib = 1024 * 1024;
        let step = |history: &mut History, label: &str, images: usize| {
            history.push(HistoryMessage::from(Message::text(Role::Assistant, label)));
            for index in 0..images {
                history.push(base64_image_message(&format!("{label}_{index}"), one_mib));
            }
        };
        let omitted = |sent: &History| -> Vec<bool> {
            sent.iter()
                .filter(|message| message.role() == Role::User)
                .map(|message| image_total(message) == 0)
                .collect()
        };
        let mut history = History::default();
        step(&mut history, "seen", 6);
        step(&mut history, "unseen", 15);

        let (sent, _, _, evicted) = evict_images_cached(ImageWindow::CLAUDE, history.clone(), None);
        assert_eq!(evicted, 6);
        assert_eq!(omitted(&sent), [vec![true; 6], vec![false; 15]].concat());

        step(&mut history, "later", 6);
        let (sent, _, _, evicted) = evict_images_cached(ImageWindow::CLAUDE, history, None);
        assert_eq!(evicted, 17);
        assert_eq!(omitted(&sent), [vec![true; 17], vec![false; 10]].concat());
    }
}
