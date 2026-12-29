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

pub(super) fn request_images(model: Model) -> ImageWindow {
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
    if !crate::sim::mutated(crate::sim::Mutation::StoredImageSizeUsesUrlLen)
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
) -> Result<(RequestHistory, bool)> {
    let limit = request_images(model);
    let full = history.full();
    let (_, start) = full.images_before(full.len());
    let (sent_before, _) = full.images_before(history.incremental_start());
    let Some(start) = start else {
        return Ok((history.clone(), false));
    };
    let mut sizes = Vec::new();
    let mut bounded = Vec::new();
    let mut seen = 0;
    for item in full.iter_from(start) {
        if crate::client::__private::is_model_generated_item(item) {
            seen = sizes.len();
        }
        for image in images(item) {
            let (size, rewrite) = sized(store, limit, image).await?;
            sizes.push(size);
            bounded.push(rewrite);
        }
    }
    let evictions = if limit == ImageWindow::CODEX {
        if history.previous_response_id().is_some() {
            seen = seen.max(sent_before);
        }
        limit.evictions(&sizes, [seen, sizes.len() - seen])
    } else {
        limit.evictions(&sizes, std::iter::repeat_n(1, sizes.len()))
    };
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
        return Ok((history.clone(), false));
    }
    let mut sent = history.clone();
    if limit == ImageWindow::CODEX {
        sent.replace_from(start, replacement, start >= history.incremental_start());
        sent.adopt_on_success();
        return Ok((sent, true));
    }
    let continued = limit.evicted_sizes(&sizes[..sent_before.min(sizes.len())]) == evicted;
    sent.replace_from(start, replacement, continued);
    Ok((sent, false))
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

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use ManagedSessionState as State;

    fn with_images(check: impl AsyncFnOnce(ImageHistory, String)) {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let blobs = Arc::new(nanocode_durability::MemoryBlobStore::new());
                let store = ImageHistory::default().with_blob_store(blobs.clone());
                let url = format!("data:image/jpeg;base64,{}", "A".repeat(4 * 1024 * 1024));
                let blob = store.store(&url).await.unwrap().unwrap();
                check(ImageHistory::default().with_blob_store(blobs), blob).await;
            });
    }

    fn batch(url: &str, count: usize) -> ResponseItem {
        ResponseItem::message(
            MessageRole::User,
            vec![ContentItem::input_image(url); count],
        )
    }

    fn small(count: usize) -> ResponseItem {
        batch(
            &format!("data:image/jpeg;base64,{}", "A".repeat(1024)),
            count,
        )
    }

    fn answer(state: &mut State, request: RequestHistory, id: &str) {
        state
            .complete_generation(
                request,
                Some(id.into()),
                [ResponseItem::message(
                    MessageRole::Assistant,
                    [ContentItem::output_text("ok")],
                )],
                None,
                true,
            )
            .unwrap();
    }

    fn legacy(blob: &str) -> State {
        let mut state = State::new(vec![batch(blob, 3)]);
        let first = state.generation_request();
        answer(&mut state, first, "one");
        state.append([batch(blob, 3)]);
        let second = state.generation_request();
        answer(&mut state, second, "old");
        state
    }

    async fn project(store: &ImageHistory, state: &State) -> RequestHistory {
        evict_images(store, &state.generation_request(), Model::Astra63)
            .await
            .unwrap()
            .0
    }

    #[test]
    fn codex_image_window_replays_stored_batches_and_invalidates_changed_prefixes() {
        with_images(async |store, blob| {
            let mut state = State::new(vec![batch(&blob, 2)]);
            let first = state.generation_request();
            answer(&mut state, first, "first");
            state.append([batch(&blob, 3), batch(&blob, 3)]);
            let sent = project(&store, &state).await;
            assert_eq!(sent.previous_response_id(), None);
            assert_eq!(
                sent.full().iter().flat_map(images).collect::<Vec<_>>(),
                vec![blob.as_str(); 6]
            );
            answer(&mut state, sent, "second");
            state.append([batch(&blob, 1)]);
            let sent = project(&store, &state).await;
            assert_eq!(sent.previous_response_id(), None);
            for history in [
                state.compaction_request(),
                state.replay_request(0..0, None).unwrap(),
            ] {
                let (projected, _) = evict_images(&store, &history, Model::Astra63)
                    .await
                    .unwrap();
                assert_eq!(projected.full().iter().flat_map(images).count(), 2);
            }
            answer(&mut state, sent, "third");
            state.append([batch(&blob, 1)]);
            assert_eq!(
                project(&store, &state).await.previous_response_id(),
                Some("third")
            );
        });
    }

    #[test]
    fn codex_image_window_reopens_accepted_tool_text_without_truncating_again() {
        with_images(async |store, blob| {
            let call = serde_json::from_value(serde_json::json!({
                "type":"function_call", "name":"read", "arguments":"{}", "call_id":"c"
            }))
            .unwrap();
            let output = FunctionOutputBody::Content(vec![
                FunctionOutputContent::InputImage {
                    image_url: blob.clone().into(),
                    detail: None,
                },
                FunctionOutputContent::InputText {
                    text: "x".repeat(47_980).into(),
                },
                FunctionOutputContent::InputText {
                    text: "ENDING".into(),
                },
            ]);
            let mut state = State::new(vec![
                call,
                ResponseItem::function_call_output("c".into(), output),
            ]);
            let first = state.generation_request();
            answer(&mut state, first, "one");
            state.append([batch(&blob, 5)]);
            let sent = project(&store, &state).await;
            answer(&mut state, sent, "two");
            let restored = ConversationState::resume_history(
                batch(&blob, 1),
                state.shared_history(),
                Some(("two", state.history_len())),
                None,
                0,
            )
            .unwrap();
            let accepted = serde_json::to_vec(&state.flattened_history()).unwrap();
            let reopened = serde_json::to_vec(&restored.managed.flattened_history()).unwrap();
            assert!(String::from_utf8_lossy(&accepted).contains("ENDING"));
            assert!(accepted == reopened);
            assert_eq!(restored.managed.previous_response_id(), Some("two"));
        });
    }

    #[test]
    fn codex_image_window_clears_an_id_covering_pre_upgrade_images() {
        with_images(async |store, blob| {
            let state = legacy(&blob);
            let mut restored = State::resume_history_with_continuation(
                state.shared_history(),
                Some(("old", state.history_len())),
            )
            .unwrap();
            restored.append([small(1)]);
            let sent = project(&store, &restored).await;
            assert_eq!(sent.previous_response_id(), None);
            assert_eq!(sent.incremental_start(), 0);
            assert_eq!(restored.history().flat_map(images).count(), 7);
        });
    }

    #[test]
    fn codex_image_window_idle_cut_keeps_live_and_reopened_batches_identical() {
        with_images(async |store, blob| {
            let mut live = State::new(vec![batch(&blob, 6)]);
            let accepted = project(&store, &live).await;
            answer(&mut live, accepted, "done");
            let summary = serde_json::from_value(
                serde_json::json!({"type":"compaction","encrypted_content":"x"}),
            )
            .unwrap();
            live.install_prepared(live.history_len(), summary, &[], &[]);
            live.commit_tail();
            let model = Model::Astra63;
            let saved = cut_history(&store, &live, model, &ModelConfig::for_sim(model))
                .await
                .unwrap();
            let mut reopened = State::resume_rendered(saved, None).unwrap();
            assert_eq!(
                serde_json::to_value(live.flattened_history()).unwrap(),
                serde_json::to_value(reopened.flattened_history()).unwrap()
            );
            let follow_up = batch(&blob, 1);
            live.append([follow_up.clone()]);
            reopened.append([follow_up]);
            let left = project(&store, &live).await;
            let right = project(&store, &reopened).await;
            assert_eq!(left.full().iter().flat_map(images).count(), 2);
            assert_eq!(right.full().iter().flat_map(images).count(), 2);
        });
    }

    #[test]
    fn codex_image_window_does_not_restore_omissions_after_compaction() {
        with_images(async |store, blob| {
            let mut live = State::new(vec![small(1)]);
            let call = serde_json::from_value(serde_json::json!({
                "type": "function_call", "name": "read", "arguments": "{}", "call_id": "c"
            }))
            .unwrap();
            live.complete_generation(
                live.generation_request(),
                Some("r".into()),
                [call],
                None,
                true,
            )
            .unwrap();
            live.append([ResponseItem::function_call_output(
                "c".into(),
                FunctionOutputBody::Content(vec![
                    FunctionOutputContent::InputImage {
                        image_url: blob.into(),
                        detail: None
                    };
                    5
                ]),
            )]);
            let sent = project(&store, &live).await;
            assert_eq!(sent.full().iter().flat_map(images).count(), 5);
            let mut cold = State::resume_history(sent.full().clone()).unwrap();
            let request = cold.generation_request();
            answer(&mut cold, request, "done");
            answer(&mut live, sent, "done");
            for state in [&mut cold, &mut live] {
                let summary = serde_json::from_value(
                    serde_json::json!({"type":"compaction","encrypted_content":"x"}),
                )
                .unwrap();
                state.install_prepared(state.history_len(), summary, &[], &[]);
                assert_eq!(
                    project(&store, state)
                        .await
                        .full()
                        .iter()
                        .flat_map(images)
                        .count(),
                    0
                );
            }
        });
    }

    #[test]
    fn codex_image_window_counts_only_retained_images_across_reopen() {
        with_images(async |store, blob| {
            let mut live = legacy(&blob);
            live.append([small(1)]);
            let sent = project(&store, &live).await;
            let mut cold = State::resume_history(sent.full().clone()).unwrap();
            let request = cold.generation_request();
            answer(&mut cold, request, "two");
            answer(&mut live, sent, "two");
            let mut retained = Vec::new();
            for state in [&mut cold, &mut live] {
                state.append([small(247)]);
                let sent = project(&store, state).await;
                answer(state, sent, "three");
                state.append([small(247)]);
                let sent = project(&store, state).await;
                retained.push((
                    sent.full().iter().flat_map(images).count(),
                    sent.previous_response_id().map(str::to_owned),
                ));
            }
            assert_eq!(retained[0], retained[1]);
            assert_eq!(retained[0].1.as_deref(), Some("three"));
        });
    }
}
