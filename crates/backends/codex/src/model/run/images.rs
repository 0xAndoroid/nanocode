use std::collections::HashMap;

use super::*;
use crate::client::responses::FunctionOutputContent;
use nanocode_durability::{agent_store_error, base64_data_url};
use nanocode_image::ImageWindow;

fn images(item: &ResponseItem) -> Vec<&str> {
    match item {
        ResponseItem::Message { content, .. } => content
            .iter()
            .filter_map(|part| match part {
                ContentItem::InputImage { image_url, .. } => Some(&**image_url),
                ContentItem::InputImageFile { file_id, .. } => Some(&**file_id),
                _ => None,
            })
            .collect(),
        ResponseItem::FunctionCallOutput {
            output: FunctionOutputBody::Content(content),
            ..
        }
        | ResponseItem::CustomToolCallOutput {
            output: FunctionOutputBody::Content(content),
            ..
        } => content
            .iter()
            .filter_map(|part| match part {
                FunctionOutputContent::InputImage { image_url, .. } => Some(&**image_url),
                FunctionOutputContent::InputImageFile { file_id, .. } => Some(&**file_id),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

#[derive(Clone)]
enum Rewrite {
    Omit(String),
    Inline(Box<str>),
}

fn rewrite(item: &mut ResponseItem, mut replace: impl FnMut(&str) -> Option<Rewrite>) {
    match item {
        ResponseItem::Message { content, .. } => {
            for part in content {
                let replacement = match part {
                    ContentItem::InputImage { image_url, .. } => replace(image_url),
                    ContentItem::InputImageFile { file_id, .. } => replace(file_id),
                    _ => continue,
                };
                match (replacement, part) {
                    (Some(Rewrite::Omit(text)), part) => {
                        *part = ContentItem::InputText { text: text.into() };
                    }
                    (Some(Rewrite::Inline(url)), ContentItem::InputImage { image_url, .. }) => {
                        *image_url = url;
                    }
                    _ => {}
                }
            }
        }
        ResponseItem::FunctionCallOutput {
            output: FunctionOutputBody::Content(content),
            ..
        }
        | ResponseItem::CustomToolCallOutput {
            output: FunctionOutputBody::Content(content),
            ..
        } => {
            for part in content {
                let replacement = match part {
                    FunctionOutputContent::InputImage { image_url, .. } => replace(image_url),
                    FunctionOutputContent::InputImageFile { file_id, .. } => replace(file_id),
                    _ => continue,
                };
                match (replacement, part) {
                    (Some(Rewrite::Omit(text)), part) => {
                        *part = FunctionOutputContent::InputText { text: text.into() };
                    }
                    (
                        Some(Rewrite::Inline(url)),
                        FunctionOutputContent::InputImage { image_url, .. },
                    ) => *image_url = url,
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn request_images(model: Model) -> ImageWindow {
    match model {
        Model::Glm53 | Model::Kimi | Model::Mimo | Model::Custom(_)
            if model.as_str().starts_with("@cf/") =>
        {
            ImageWindow::WORKERS_AI_GATEWAY
        }
        Model::Glm53 | Model::Kimi | Model::Mimo | Model::Custom(_) => ImageWindow::GATEWAY,
        _ => ImageWindow::CODEX,
    }
}

fn bound(limit: ImageWindow, image: &str) -> Option<Rewrite> {
    let (_, data) = base64_data_url(image)?;
    Some(match limit.bound(data)? {
        Ok((data, media_type)) => {
            Rewrite::Inline(format!("data:{media_type};base64,{data}").into_boxed_str())
        }
        Err(text) => Rewrite::Omit(text.to_owned()),
    })
}

async fn sized(
    store: &ImageHistory,
    limit: ImageWindow,
    image: &str,
) -> Result<(usize, Option<Rewrite>)> {
    if limit.image_bytes().is_some()
        && !crate::sim::mutated(crate::sim::Mutation::StoredImageSizeUsesUrlLen)
        && let Some(size) = store
            .bounded_size(limit, image)
            .await
            .map_err(agent_store_error)?
    {
        return Ok(match size {
            Ok(size) => (size, None),
            Err(text) => (0, Some(Rewrite::Omit(text.to_owned()))),
        });
    }
    let data_len = |image: &str| base64_data_url(image).map_or(image.len(), |(_, data)| data.len());
    let bounded = bound(limit, image);
    let size = match &bounded {
        Some(Rewrite::Inline(url)) => data_len(url),
        Some(Rewrite::Omit(_)) => 0,
        None => data_len(image),
    };
    Ok((size, bounded))
}

pub(super) async fn evict_images(
    store: &ImageHistory,
    history: &RequestHistory,
    model: Model,
) -> Result<RequestHistory> {
    let limit = request_images(model);
    let full = history.full();
    let (_, start) = full.images_before(full.len());
    let (sent_before, _) = full.images_before(history.incremental_start());
    let Some(start) = start else {
        return Ok(history.clone());
    };
    let mut sizes = Vec::new();
    let mut bounded = Vec::new();
    for item in full.iter_from(start) {
        for image in images(item) {
            let (size, rewrite) = sized(store, limit, image).await?;
            sizes.push(size);
            bounded.push(rewrite);
        }
    }
    let evictions = limit.evictions(&sizes, std::iter::repeat_n(1, sizes.len()));
    let evicted = evictions.evicted();
    let mut ordinal = 0;
    let mut changed = false;
    let replacement = full
        .iter_from(start)
        .cloned()
        .map(|mut item| {
            rewrite(&mut item, |image| {
                let rewrite = evictions
                    .omitted(ordinal, image)
                    .map(Rewrite::Omit)
                    .or_else(|| bounded[ordinal].take());
                ordinal += 1;
                changed |= rewrite.is_some();
                rewrite
            });
            item
        })
        .collect();
    if !changed {
        return Ok(history.clone());
    }
    let continued = limit.evicted_sizes(&sizes[..sent_before.min(sizes.len())]) == evicted;
    let mut sent = history.clone();
    sent.replace_from(start, replacement, continued);
    Ok(sent)
}

pub(super) fn omit_images(history: &RequestHistory) -> Option<RequestHistory> {
    let full = history.full();
    let start = full.images_before(full.len()).1?;
    let replacement = full
        .iter_from(start)
        .cloned()
        .map(|mut item| {
            rewrite(&mut item, |_| {
                Some(Rewrite::Omit(
                    "[image omitted after the provider rejected its data]".to_owned(),
                ))
            });
            item
        })
        .collect();
    let mut sent = history.clone();
    sent.replace_from(start, replacement, false);
    Some(sent)
}

pub(super) async fn inline_images(
    store: &ImageHistory,
    history: RequestHistory,
    model: Model,
) -> Result<RequestHistory> {
    let limit = request_images(model);
    let full = history.full();
    let (_, Some(first)) = full.images_before(full.len()) else {
        return Ok(history);
    };
    let mut start = None;
    let mut loaded = HashMap::new();
    for (index, item) in full.iter_from(first).enumerate() {
        let index = first + index;
        for url in images(item) {
            if loaded.contains_key(url) {
                continue;
            }
            let Some(data) = store.inline(url).await.map_err(agent_store_error)? else {
                continue;
            };
            start.get_or_insert(index);
            let sent =
                bound(limit, &data).unwrap_or_else(|| Rewrite::Inline(data.into_boxed_str()));
            loaded.insert(url.to_owned(), sent);
        }
    }
    let Some(start) = start else {
        return Ok(history);
    };
    let replacement = full
        .iter_from(start)
        .cloned()
        .map(|mut item| {
            rewrite(&mut item, |url| loaded.get(url).cloned());
            item
        })
        .collect();
    let mut sent = history.clone();
    sent.replace_from(start, replacement, true);
    Ok(sent)
}
