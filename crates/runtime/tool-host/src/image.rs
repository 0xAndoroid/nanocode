pub use nanocode_image::*;

use std::sync::Arc;

use nanocode_durability_core::{BlobUrl, StoreError, base64_data_url};
use nanocode_sync::AtomMap;
use nanocode_types_core::{
    PromptInput, UserInput,
    responses::ContentItem,
    tools::{ToolOutputBody, ToolOutputContent},
};

pub use nanocode_durability_core::SharedBlobStore;

#[derive(Clone, Default)]
pub struct ImageHistory {
    blobs: Option<SharedBlobStore>,
    inlined: bool,
    sizes: Arc<StoredSizes>,
}

#[derive(Default)]
struct StoredSizes {
    stored: AtomMap<String, usize>,
    bounded: AtomMap<(String, usize), Result<usize, &'static str>>,
}

impl std::fmt::Debug for ImageHistory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ImageHistory")
            .field("blob_store", &self.blobs.is_some())
            .field("inlined", &self.inlined)
            .finish()
    }
}

impl ImageHistory {
    #[must_use]
    pub fn with_blob_store(mut self, store: SharedBlobStore) -> Self {
        self.blobs = Some(store);
        self
    }

    #[must_use]
    pub const fn inlined(mut self) -> Self {
        self.inlined = true;
        self
    }

    #[must_use]
    pub const fn is_inlined(&self) -> bool {
        self.inlined
    }

    #[must_use]
    pub const fn has_blob_store(&self) -> bool {
        self.blobs.is_some()
    }

    pub async fn inline(&self, url: &str) -> Result<Option<String>, StoreError> {
        let Some(blob) = BlobUrl::parse(url) else {
            return Ok(None);
        };
        let Some(store) = &self.blobs else {
            return Err(StoreError::Backend(format!(
                "image {url} needs a blob store, but none is configured"
            )));
        };
        blob.load_data_url(store.as_ref()).await.map(Some)
    }

    pub async fn stored_size(&self, url: &str) -> Result<Option<usize>, StoreError> {
        if !BlobUrl::is_blob_url(url) {
            return Ok(None);
        }
        if let Some(size) = self.sizes.stored.get(url) {
            return Ok(Some(size));
        }
        let loaded = self.inline(url).await?;
        let Some((_, data)) = loaded.as_deref().and_then(base64_data_url) else {
            return Ok(None);
        };
        self.sizes.stored.insert(url.to_owned(), data.len());
        Ok(Some(data.len()))
    }

    pub async fn bounded_size(
        &self,
        window: ImageWindow,
        url: &str,
    ) -> Result<Option<Result<usize, &'static str>>, StoreError> {
        let Some(stored) = self.stored_size(url).await? else {
            return Ok(None);
        };
        let Some(limit) = window.image_bytes().filter(|limit| stored > *limit) else {
            return Ok(Some(Ok(stored)));
        };
        let key = (url.to_owned(), limit);
        if let Some(size) = self.sizes.bounded.get(&key) {
            return Ok(Some(size));
        }
        let loaded = self.inline(url).await?;
        let Some((_, data)) = loaded.as_deref().and_then(base64_data_url) else {
            return Ok(None);
        };
        let size = window.bound(data).map_or(Ok(data.len()), |bounded| {
            bounded.map(|(data, _)| data.len())
        });
        self.sizes.bounded.insert(key, size);
        Ok(Some(size))
    }

    pub async fn store(&self, url: &str) -> Result<Option<String>, StoreError> {
        let Some(store) = self.blobs.as_ref().filter(|_| !self.inlined) else {
            return Ok(None);
        };
        let Some(blob) = BlobUrl::store_data_url(store.as_ref(), url).await? else {
            return Ok(None);
        };
        let blob = blob.to_string();
        if let Some((_, data)) = base64_data_url(url) {
            self.sizes.stored.insert(blob.clone(), data.len());
        }
        Ok(Some(blob))
    }

    pub async fn store_prompt(&self, input: &mut PromptInput) -> Result<(), StoreError> {
        nanocode_image::prepare_prompt_images(input).await;
        let PromptInput::Content(items) = input else {
            return Ok(());
        };
        for item in items {
            if let UserInput::Image { image_url, .. } = item
                && let Some(blob) = self.store(image_url).await?
            {
                *image_url = blob;
            }
        }
        Ok(())
    }

    pub async fn load_prompt(&self, input: &mut PromptInput) -> Result<(), StoreError> {
        let PromptInput::Content(items) = input else {
            return Ok(());
        };
        for item in items {
            let UserInput::Image { image_url, .. } = item else {
                continue;
            };
            if !BlobUrl::is_blob_url(image_url) {
                continue;
            }
            if self.blobs.is_none() {
                *item = UserInput::Text {
                    text: format!(
                        "image content omitted because no blob store is configured to read {image_url}"
                    ),
                };
                continue;
            }
            if let Some(data) = self.inline(image_url).await? {
                *image_url = data;
            }
        }
        Ok(())
    }

    pub async fn prepare_user_input(
        &self,
        input: &PromptInput,
    ) -> Result<Vec<ContentItem>, StoreError> {
        let mut content = if has_blob_image(input) {
            let mut loaded = input.clone();
            self.load_prompt(&mut loaded).await?;
            nanocode_image::prepare_user_input(&loaded).await
        } else {
            nanocode_image::prepare_user_input(input).await
        };
        for item in &mut content {
            if let ContentItem::InputImage { image_url, .. } = item
                && let Some(blob) = self.store(image_url).await?
            {
                *image_url = blob.into_boxed_str();
            }
            if matches!(item, ContentItem::InputFile { .. })
                && crate::sim::mutated(crate::sim::Mutation::PromptFileOmitted)
            {
                *item = ContentItem::input_text("[document omitted]");
            }
        }
        Ok(content)
    }

    pub async fn prepare_output_images(
        &self,
        output: &mut ToolOutputBody,
    ) -> Result<(), StoreError> {
        nanocode_image::prepare_output_images(output).await;
        let ToolOutputBody::Content(content) = output else {
            return Ok(());
        };
        for item in content {
            if let ToolOutputContent::InputImage { image_url, .. } = item
                && let Some(blob) = self.store(image_url).await?
            {
                *image_url = blob;
            }
        }
        Ok(())
    }
}

fn has_blob_image(input: &PromptInput) -> bool {
    let PromptInput::Content(items) = input else {
        return false;
    };
    items.iter().any(
        |item| matches!(item, UserInput::Image { image_url, .. } if BlobUrl::is_blob_url(image_url)),
    )
}
