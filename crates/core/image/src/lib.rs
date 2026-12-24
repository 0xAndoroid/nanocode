use std::{
    collections::{HashMap, VecDeque},
    path::Path,
    sync::{Arc, LazyLock},
};

use nanocode_sync::Swap;
use nanocode_sys::base64::STANDARD;
mod bmp;
mod codec;
mod decode;
mod elision;
mod metadata;
mod pam;
pub mod pdf;
mod pixels;
mod pnm;
mod resample;
mod thumbnail;
mod tool_text;
mod window;

pub use codec::{Builtin, Codec, Encoding, Filter, encode, install};
pub use decode::{
    DEFAULT_ALLOC_BYTES_MAX, DecodeError, Decoded, Decoder, Format, Header, Limits, dimensions,
    guess_format,
};
pub use elision::{
    ElidedImage, ElisionMessage, ElisionMessageKind, ElisionPlan, ToolImage, ToolImageSource,
    elision_placeholder, finished_turns_end, plan_elision,
};
pub use pdf::{PDF_PAGE_TEXT_TOKENS, pdf_pages};
pub use pixels::{Image, Pixels, RgbLayout};
pub use resample::lanczos3;
pub use thumbnail::thumbnail;
pub use tool_text::{omit_image_data, omit_image_data_from_text};
pub use window::{Evictions, ImageWindow};

use nanocode_digest::Sha1;
pub use nanocode_types_core::{FileDetail, ImageDetail};
use nanocode_types_core::{PromptInput, UserInput, responses::ContentItem};

use nanocode_types_core::tools::{ToolOutputBody, ToolOutputContent};

pub const IMAGE_PROCESSING_ERROR_PLACEHOLDER: &str =
    "image content omitted because it could not be processed";
const IMAGE_TOO_LARGE_PLACEHOLDER: &str =
    "image content omitted because it exceeded the supported size limit; use a smaller image";
const REMOTE_IMAGE_URL_PLACEHOLDER: &str =
    "image content omitted because remote image URLs are not supported";

const DATA_URL_PREFIX: &str = "data:";
const IMAGE_URL_PREFIX: &str = "data:image/";
const JPEG_QUALITY: u8 = 85;
const PNG_KEEP_MAX_BYTES: usize = 512 * 1024;
const BASE64_ERROR: &str = "Base64Error";
const PROMPT_IMAGE_PATCH_SIZE: u32 = 32;
const WASM_INPUT_COPIES: u64 = 4;
const MAX_PROMPT_IMAGE_INPUT_BYTES: usize = if cfg!(target_family = "wasm") {
    (MAX_PROMPT_IMAGE_DECODE_BYTES / WASM_INPUT_COPIES).div_ceil(3) as usize * 4
} else {
    1024 * 1024 * 1024
};

#[cfg(target_family = "wasm")]
const MAX_PROMPT_IMAGE_DECODE_BYTES: u64 = 40 * 1024 * 1024;
#[cfg(not(target_family = "wasm"))]
const MAX_PROMPT_IMAGE_DECODE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_IMAGE_CACHE_ENTRIES: usize = 32;
const MAX_IMAGE_CACHE_BYTES: usize = if cfg!(target_family = "wasm") {
    2 * 1024 * 1024
} else {
    64 * 1024 * 1024
};

const HIGH_DETAIL_LIMITS: PromptImageResizeLimits = PromptImageResizeLimits {
    max_dimension: 1568,
    max_patches: 2_401,
};
pub const HIGH_DETAIL_MAX_EDGE: u32 = HIGH_DETAIL_LIMITS.max_dimension;
const ORIGINAL_DETAIL_LIMITS: PromptImageResizeLimits = PromptImageResizeLimits {
    max_dimension: 6000,
    max_patches: 10_000,
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct PromptImageResizeLimits {
    max_dimension: u32,
    max_patches: u32,
}

#[derive(Clone)]
pub struct EncodedImage {
    pub bytes: Arc<[u8]>,
    pub mime: &'static str,
}

impl EncodedImage {
    pub fn into_data_url(self) -> String {
        encode_data_url(self.mime, &self.bytes)
    }
}

fn encode_data_url(mime: &str, bytes: &[u8]) -> String {
    let mut url =
        String::with_capacity("data:;base64,".len() + mime.len() + encoded_length(bytes.len()));
    url.push_str("data:");
    url.push_str(mime);
    url.push_str(";base64,");
    STANDARD.encode_string(bytes, &mut url);
    url
}

const fn encoded_length(bytes: usize) -> usize {
    nanocode_sys::base64::encoded_length(bytes, true)
        .expect("base64 length of an in-memory buffer fits in usize")
}

struct ImageMetadata {
    icc_profile: Option<Vec<u8>>,
    exif: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ImageCacheKey {
    digest: [u8; 20],
    limits: PromptImageResizeLimits,
    max_bytes: Option<usize>,
}

#[derive(Clone, Default)]
struct ImageCache {
    entries: HashMap<ImageCacheKey, EncodedImage>,
    order: VecDeque<ImageCacheKey>,
    bytes: usize,
    sizes: HashMap<[u8; 20], (u32, u32)>,
    decoded: VecDeque<[u8; 20]>,
}

impl ImageCache {
    fn get(&mut self, key: &ImageCacheKey) -> Option<EncodedImage> {
        let image = self.entries.get(key)?.clone();
        self.order.retain(|candidate| candidate != key);
        self.order.push_back(*key);
        Some(image)
    }

    fn insert(&mut self, key: ImageCacheKey, image: EncodedImage) {
        self.insert_with_limits(key, image, MAX_IMAGE_CACHE_ENTRIES, MAX_IMAGE_CACHE_BYTES);
    }

    fn insert_with_limits(
        &mut self,
        key: ImageCacheKey,
        image: EncodedImage,
        entry_capacity: usize,
        byte_capacity: usize,
    ) {
        if image.bytes.len() > byte_capacity {
            return;
        }
        if let Some(previous) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(previous.bytes.len());
            self.order.retain(|candidate| *candidate != key);
        }
        self.bytes = self.bytes.saturating_add(image.bytes.len());
        self.entries.insert(key, image);
        self.order.push_back(key);
        while self.entries.len() > entry_capacity || self.bytes > byte_capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(evicted.bytes.len());
            }
        }
    }

    fn remember(&mut self, digest: [u8; 20], size: (u32, u32)) {
        if self.sizes.insert(digest, size).is_some() {
            return;
        }
        self.decoded.push_back(digest);
        if self.decoded.len() > MAX_IMAGE_CACHE_ENTRIES
            && let Some(oldest) = self.decoded.pop_front()
        {
            self.sizes.remove(&oldest);
        }
    }
}

static IMAGE_CACHE: LazyLock<Swap<ImageCache>> = LazyLock::new(Swap::default);

fn cached_image(key: &ImageCacheKey) -> Option<EncodedImage> {
    let mut image = None;
    IMAGE_CACHE.rcu(|cache| {
        let mut cache = ImageCache::clone(cache);
        image = cache.get(key);
        cache
    });
    image
}

fn cache_image(key: ImageCacheKey, image: EncodedImage) {
    IMAGE_CACHE.rcu(|cache| {
        let mut cache = ImageCache::clone(cache);
        cache.insert(key, image.clone());
        cache
    });
}

fn remember_size(digest: [u8; 20], size: (u32, u32)) {
    IMAGE_CACHE.rcu(|cache| {
        let mut cache = ImageCache::clone(cache);
        cache.remember(digest, size);
        cache
    });
}

#[derive(Debug)]
enum ImagePreparationError {
    RemoteUrlUnsupported,
    UnknownFormat(std::path::PathBuf),
    ImageTooLarge {
        representation: &'static str,
        size: usize,
        max: usize,
    },
    Processing(String),
}

impl std::fmt::Display for ImagePreparationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownFormat(path) => write!(
                formatter,
                "unable to identify image at `{}`: {}",
                path.display(),
                DecodeError::UnknownFormat
            ),
            Self::RemoteUrlUnsupported => {
                formatter.write_str("remote image URLs are not supported")
            }
            Self::ImageTooLarge {
                representation,
                size,
                max,
            } => write!(
                formatter,
                "image {representation} is too large ({size} bytes; max {max} bytes)"
            ),
            Self::Processing(value) => write!(formatter, "{value}"),
        }
    }
}

impl std::error::Error for ImagePreparationError {}

impl ImagePreparationError {
    const fn placeholder(&self) -> &'static str {
        match self {
            Self::RemoteUrlUnsupported => REMOTE_IMAGE_URL_PLACEHOLDER,
            Self::ImageTooLarge { .. } => IMAGE_TOO_LARGE_PLACEHOLDER,
            Self::UnknownFormat(_) | Self::Processing(_) => IMAGE_PROCESSING_ERROR_PLACEHOLDER,
        }
    }
}

pub async fn prepare_output_images(output: &mut ToolOutputBody) {
    omit_image_data(output);
    if let ToolOutputBody::Content(content) = output {
        for item in content {
            if let ToolOutputContent::InputImageFile { file_id, .. } = item
                && !nanocode_types_core::responses::valid_image_file_id(file_id)
            {
                *item = ToolOutputContent::InputText {
                    text: "Image file reference is malformed".to_owned(),
                };
            }
        }
    }
    prepare_image_attachments(output).await;
}

#[allow(
    clippy::unused_async,
    reason = "WASM prepares images inline without a blocking pool"
)]
pub async fn prepare_image_attachments(output: &mut ToolOutputBody) {
    let ToolOutputBody::Content(content) = output else {
        return;
    };
    if !content
        .iter()
        .any(|item| matches!(item, ToolOutputContent::InputImage { .. }))
    {
        return;
    }
    let content = std::mem::take(content);
    #[cfg(target_family = "wasm")]
    {
        *output = ToolOutputBody::Content(prepare_content(content));
        output.replace_invalid_image_envelopes();
    }
    #[cfg(not(target_family = "wasm"))]
    match nanocode_platform::spawn_blocking(move || prepare_content(content)).await {
        Ok(prepared) => {
            let ToolOutputBody::Content(output) = output else {
                return;
            };
            *output = prepared;
        }
        Err(error) => {
            nanocode_trace::warn!(%error, "failed to join image preparation task");
            *output = ToolOutputBody::Content(vec![ToolOutputContent::InputText {
                text: IMAGE_PROCESSING_ERROR_PLACEHOLDER.to_owned(),
            }]);
        }
    }
}

/// Whether any item holds an image `prepare_history_images` would prepare, so a
/// caller can skip copying a history that has none.
pub fn history_has_images<'a>(
    items: impl IntoIterator<Item = &'a nanocode_types_core::responses::ResponseItem>,
) -> bool {
    use nanocode_types_core::responses::{FunctionOutputBody, FunctionOutputContent, ResponseItem};
    items.into_iter().any(|item| match item {
        ResponseItem::Message { content, .. } => content
            .iter()
            .any(|part| matches!(part, ContentItem::InputImage { .. })),
        ResponseItem::FunctionCallOutput { output, .. }
        | ResponseItem::CustomToolCallOutput { output, .. } => match output {
            FunctionOutputBody::Content(content) => content
                .iter()
                .any(|part| matches!(part, FunctionOutputContent::InputImage { .. })),
            _ => false,
        },
        _ => false,
    })
}

pub fn prepare_history_images(items: &mut [nanocode_types_core::responses::ResponseItem]) -> bool {
    use nanocode_types_core::responses::{FunctionOutputBody, FunctionOutputContent, ResponseItem};
    let mut changed = false;
    for item in items {
        match item {
            ResponseItem::Message { content, .. } => {
                for part in content {
                    if let ContentItem::InputImage { image_url, detail } = part {
                        let mut url = image_url.to_string();
                        match prepare_image(&mut url, detail.unwrap_or(ImageDetail::Auto)) {
                            Ok(()) => {
                                changed |= url != image_url.as_ref();
                                *image_url = url.into_boxed_str();
                            }
                            Err(error) => {
                                *part = ContentItem::input_text(error.placeholder());
                                changed = true;
                            }
                        }
                    }
                }
            }
            ResponseItem::FunctionCallOutput { output, .. }
            | ResponseItem::CustomToolCallOutput { output, .. } => {
                let FunctionOutputBody::Content(content) = output else {
                    continue;
                };
                for part in content {
                    if let FunctionOutputContent::InputImage { image_url, detail } = part {
                        let mut url = image_url.to_string();
                        match prepare_image(&mut url, detail.unwrap_or(ImageDetail::Auto)) {
                            Ok(()) => {
                                changed |= url != image_url.as_ref();
                                *image_url = url.into_boxed_str();
                            }
                            Err(error) => {
                                *part = FunctionOutputContent::InputText {
                                    text: error.placeholder().into(),
                                };
                                changed = true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    changed
}

#[allow(
    clippy::unused_async,
    reason = "WASM prepares images inline without a blocking pool"
)]
pub async fn prepare_user_input(input: &PromptInput) -> Vec<ContentItem> {
    let input = match input {
        PromptInput::Text(text) => vec![UserInput::Text { text: text.clone() }],
        PromptInput::Content(items) => items.clone(),
    };
    #[cfg(target_family = "wasm")]
    {
        prepare_user_content(input)
    }
    #[cfg(not(target_family = "wasm"))]
    if !input.iter().any(|item| {
        matches!(
            item,
            UserInput::Image { .. }
                | UserInput::LocalImage { .. }
                | UserInput::Audio { .. }
                | UserInput::LocalAudio { .. }
                | UserInput::File { .. }
        )
    }) {
        return prepare_user_content(input);
    }
    #[cfg(not(target_family = "wasm"))]
    match nanocode_platform::spawn_blocking(move || prepare_user_content(input)).await {
        Ok(content) => content,
        Err(error) => {
            nanocode_trace::warn!(%error, "failed to join user image preparation task");
            vec![input_text(IMAGE_PROCESSING_ERROR_PLACEHOLDER)]
        }
    }
}

pub fn prepare_embedded_output_images(output: &mut ToolOutputBody) {
    omit_image_data(output);
    if let ToolOutputBody::Content(content) = output {
        *content = prepare_content(std::mem::take(content));
    }
    output.replace_invalid_image_envelopes();
}

pub fn prepare_embedded_user_input(input: &PromptInput) -> Vec<ContentItem> {
    let input = match input {
        PromptInput::Text(text) => vec![UserInput::Text { text: text.clone() }],
        PromptInput::Content(items) => items.clone(),
    };
    prepare_user_content_for_host(input, true)
}

fn prepare_user_content(input: Vec<UserInput>) -> Vec<ContentItem> {
    prepare_user_content_for_host(input, cfg!(target_family = "wasm"))
}

fn prepare_user_content_for_host(input: Vec<UserInput>, embedded: bool) -> Vec<ContentItem> {
    #[cfg(target_family = "wasm")]
    let _ = embedded;
    let mut content = Vec::with_capacity(input.len());
    #[cfg(not(target_family = "wasm"))]
    let mut image_index = 0;
    for item in input {
        match item {
            UserInput::Text { text } => content.push(input_text(text)),
            UserInput::ImageFile { file_id, detail } => {
                if nanocode_types_core::responses::valid_image_file_id(&file_id) {
                    content.push(ContentItem::InputImageFile {
                        file_id: file_id.into_boxed_str(),
                        detail,
                    });
                } else {
                    content.push(input_text("Image file reference is malformed"));
                }
            }
            UserInput::Image { image_url, detail } => {
                #[cfg(not(target_family = "wasm"))]
                {
                    image_index += 1;
                }
                content.push(prepare_user_image(
                    image_url,
                    detail.unwrap_or(ImageDetail::High),
                ));
            }
            #[cfg(target_family = "wasm")]
            UserInput::LocalImage { path, .. } => {
                content.push(input_text(format!(
                    "Local image paths are unavailable in browser WASM: {}",
                    path.display()
                )));
            }
            #[cfg(not(target_family = "wasm"))]
            UserInput::LocalImage { path, detail } => {
                if embedded {
                    content.push(input_text(format!(
                        "Local image paths are unavailable in browser WASM: {}",
                        path.display()
                    )));
                    continue;
                }
                image_index += 1;
                let detail = detail.unwrap_or(ImageDetail::High);
                match std::fs::read(&path) {
                    Ok(bytes) => {
                        content.push(input_text(format!(
                            "<image name=[Image #{image_index}] path=\"{}\">",
                            path.display()
                        )));
                        content.push(prepare_user_image(
                            encode_data_url("application/octet-stream", &bytes),
                            detail,
                        ));
                        content.push(input_text("</image>"));
                    }
                    Err(error) => content.push(input_text(format!(
                        "Codex could not read the local image at `{}`: {error}",
                        path.display()
                    ))),
                }
            }
            UserInput::Audio { audio_url } => {
                content.push(prepare_user_audio(audio_url));
            }
            #[cfg(target_family = "wasm")]
            UserInput::LocalAudio { path } => {
                content.push(input_text(format!(
                    "Local audio paths are unavailable in browser WASM: {}",
                    path.display()
                )));
            }
            #[cfg(not(target_family = "wasm"))]
            UserInput::LocalAudio { path } => {
                if embedded {
                    content.push(input_text(format!(
                        "Local audio paths are unavailable in browser WASM: {}",
                        path.display()
                    )));
                    continue;
                }
                content.push(prepare_local_user_audio(&path));
            }
            UserInput::File {
                file_data,
                filename,
            } => {
                content.push(prepare_user_file(file_data, filename));
            }
        }
    }
    content
}

fn prepare_user_file(file_data: String, filename: Option<String>) -> ContentItem {
    match pdf::validate_pdf_data_url(&file_data) {
        Ok(_) => {
            let file_data = pdf::canonicalize_pdf_data_url(&file_data).unwrap_or(file_data);
            let filename = Some(
                filename
                    .as_deref()
                    .map_or_else(
                        || pdf::DEFAULT_PDF_FILENAME.to_owned(),
                        pdf::sanitize_pdf_filename,
                    )
                    .into_boxed_str(),
            );
            ContentItem::InputFile {
                file_data: file_data.into_boxed_str(),
                filename,
                detail: None,
            }
        }
        Err(error) => {
            nanocode_trace::warn!(%error, "failed to prepare message file");
            input_text(format!("[document omitted: {error}]"))
        }
    }
}

fn prepare_user_audio(audio_url: String) -> ContentItem {
    match nanocode_audio::validate_audio_data_url(&audio_url, None) {
        Ok(info) => {
            let url = nanocode_audio::canonicalize_audio_data_url(&audio_url, info.media_type)
                .unwrap_or(audio_url);
            ContentItem::InputAudio {
                audio_url: url.into_boxed_str(),
                format: None,
            }
        }
        Err(error) => {
            nanocode_trace::warn!(%error, "failed to prepare message audio");
            input_text(format!("[audio omitted: {error}]"))
        }
    }
}

#[cfg(not(target_family = "wasm"))]
fn prepare_local_user_audio(path: &Path) -> ContentItem {
    use std::io::Read as _;
    let max_raw = nanocode_audio::MAX_AUDIO_RAW_BYTES as u64;
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) => {
            return input_text(format!(
                "Codex could not read the local audio at `{}`: {error}",
                path.display()
            ));
        }
    };
    let metadata = match file.metadata() {
        Ok(metadata) if metadata.is_file() => metadata,
        Ok(_) => {
            return input_text(format!(
                "Codex could not read the local audio at `{}`: path is not a file",
                path.display()
            ));
        }
        Err(error) => {
            return input_text(format!(
                "Codex could not read the local audio at `{}`: {error}",
                path.display()
            ));
        }
    };
    if metadata.len() > max_raw {
        return input_text(format!(
            "[audio omitted: local audio `{}` is {} bytes, exceeding the {max_raw}-byte inline limit]",
            path.display(),
            metadata.len()
        ));
    }
    let mut bytes = Vec::new();
    if let Err(error) = file.take(max_raw.saturating_add(1)).read_to_end(&mut bytes) {
        return input_text(format!(
            "Codex could not read the local audio at `{}`: {error}",
            path.display()
        ));
    }
    if bytes.len() as u64 > max_raw {
        return input_text(format!(
            "[audio omitted: local audio `{}` exceeded the {max_raw}-byte inline limit while reading]",
            path.display()
        ));
    }
    match nanocode_audio::load_audio_for_prompt(path, &bytes, None) {
        Ok(loaded) => ContentItem::InputAudio {
            audio_url: loaded.audio_url.into_boxed_str(),
            format: loaded.format,
        },
        Err(error) => {
            nanocode_trace::warn!(%error, path = %path.display(), "failed to prepare local message audio");
            input_text(format!("[audio omitted: {error}]"))
        }
    }
}

fn prepare_user_image(mut image_url: String, detail: ImageDetail) -> ContentItem {
    match prepare_image(&mut image_url, detail) {
        Ok(()) => ContentItem::InputImage {
            image_url: image_url.into_boxed_str(),
            detail: Some(detail),
        },
        Err(error) => {
            nanocode_trace::warn!(%error, "failed to prepare message image");
            input_text(error.placeholder())
        }
    }
}

fn input_text(text: impl Into<String>) -> ContentItem {
    ContentItem::InputText {
        text: text.into().into_boxed_str(),
    }
}

pub fn prepare_content(mut content: Vec<ToolOutputContent>) -> Vec<ToolOutputContent> {
    for item in &mut content {
        let ToolOutputContent::InputImage { image_url, detail } = item else {
            continue;
        };
        if let Err(error) = prepare_image(image_url, *detail) {
            nanocode_trace::warn!(%error, "failed to prepare tool output image");
            *item = ToolOutputContent::InputText {
                text: error.placeholder().to_owned(),
            };
        }
    }
    content
}

fn prepare_image(image_url: &mut String, detail: ImageDetail) -> Result<(), ImagePreparationError> {
    if is_remote_image_url(image_url) {
        return Err(ImagePreparationError::RemoteUrlUnsupported);
    }
    if !is_data_url(image_url) {
        return Ok(());
    }
    let limits = detail_limits(detail);
    let bytes = decode_data_url(image_url, MAX_PROMPT_IMAGE_INPUT_BYTES)?;
    *image_url =
        load_for_prompt_bytes(Path::new("<data-url-image>"), bytes, limits)?.into_data_url();
    Ok(())
}

#[allow(
    clippy::unused_async,
    reason = "WASM prepares images inline without a blocking pool"
)]
pub async fn prepare_base64_images(
    images: Vec<String>,
    max_dimension: u32,
) -> Vec<Result<(String, &'static str), &'static str>> {
    if images.is_empty() {
        return Vec::new();
    }
    let prepare = move |images: Vec<String>| {
        images
            .iter()
            .map(|data| prepare_base64_image(data, max_dimension))
            .collect()
    };
    #[cfg(target_family = "wasm")]
    {
        prepare(images)
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let count = images.len();
        match nanocode_platform::spawn_blocking(move || prepare(images)).await {
            Ok(prepared) => prepared,
            Err(error) => {
                nanocode_trace::warn!(%error, "failed to join base64 image preparation task");
                vec![Err(IMAGE_PROCESSING_ERROR_PLACEHOLDER); count]
            }
        }
    }
}

fn prepare_base64_image(
    data: &str,
    max_dimension: u32,
) -> Result<(String, &'static str), &'static str> {
    let limits = PromptImageResizeLimits {
        max_dimension: ORIGINAL_DETAIL_LIMITS.max_dimension.min(max_dimension),
        ..ORIGINAL_DETAIL_LIMITS
    };
    decode_base64(data, MAX_PROMPT_IMAGE_INPUT_BYTES)
        .and_then(|bytes| load_for_prompt_bytes(Path::new("<base64-image>"), bytes, limits))
        .map(|image| (STANDARD.encode(image.bytes), image.mime))
        .map_err(|error| {
            nanocode_trace::warn!(%error, "failed to prepare base64 image");
            error.placeholder()
        })
}

pub(crate) fn bound_base64(
    data: &str,
    max_base64_bytes: usize,
) -> Result<(String, &'static str), &'static str> {
    decode_base64(data, MAX_PROMPT_IMAGE_INPUT_BYTES)
        .and_then(|bytes| bound_bytes(bytes, max_base64_bytes / 4 * 3))
        .map(|image| (STANDARD.encode(image.bytes), image.mime))
        .map_err(|error| {
            nanocode_trace::warn!(%error, "failed to bound image size");
            error.placeholder()
        })
}

fn check_prompt_memory(
    (width, height): (u32, u32),
    decoded: u64,
    encoded: usize,
) -> Result<(), ImagePreparationError> {
    let (representation, size) = if cfg!(target_family = "wasm") {
        let pixels = u64::from(width) * u64::from(height);
        let rgba_and_rgb =
            pixels.saturating_mul((size_of::<[u8; 4]>() + size_of::<[u8; 3]>()) as u64);
        let scratch = decoded.max(rgba_and_rgb);
        let staging = (encoded as u64).saturating_mul(WASM_INPUT_COPIES);
        (
            "working memory",
            decoded.saturating_add(scratch).saturating_add(staging),
        )
    } else {
        ("decoded pixels", decoded)
    };
    if size > MAX_PROMPT_IMAGE_DECODE_BYTES {
        return Err(ImagePreparationError::ImageTooLarge {
            representation,
            size: usize::try_from(size).unwrap_or(usize::MAX),
            max: MAX_PROMPT_IMAGE_DECODE_BYTES as usize,
        });
    }
    Ok(())
}

fn decode_prompt(
    bytes: &[u8],
    format: Format,
    decode_error: impl Fn(DecodeError) -> ImagePreparationError,
) -> Result<Decoded, ImagePreparationError> {
    let limits = Limits {
        alloc_bytes_max: if cfg!(target_family = "wasm") && format == Format::Png {
            MAX_PROMPT_IMAGE_DECODE_BYTES / WASM_INPUT_COPIES
        } else {
            MAX_PROMPT_IMAGE_DECODE_BYTES
        },
        dimension_max: resample::MAX_PROMPT_AXIS,
    };
    let decoder = Decoder::new(bytes, format, limits).map_err(&decode_error)?;
    check_prompt_memory(decoder.dimensions(), decoder.total_bytes(), bytes.len())?;
    decoder.decode().map_err(decode_error)
}

fn bound_bytes(bytes: Vec<u8>, max_bytes: usize) -> Result<EncodedImage, ImagePreparationError> {
    let key = ImageCacheKey {
        digest: Sha1::digest(&bytes),
        limits: HIGH_DETAIL_LIMITS,
        max_bytes: Some(max_bytes),
    };
    if let Some(image) = cached_image(&key) {
        return Ok(image);
    }
    let decode_error = |error: DecodeError| {
        ImagePreparationError::Processing(format!("unable to decode image: {error}"))
    };
    let format = guess_format(&bytes).ok_or_else(|| decode_error(DecodeError::UnknownFormat))?;
    let source = decode_prompt(&bytes, format, decode_error)?.image;
    let source = flatten(&source).map_err(ImagePreparationError::Processing)?;
    let (mut width, mut height) = (source.width(), source.height());
    loop {
        let resized = ((width, height) != (source.width(), source.height()))
            .then(|| thumbnail(&source, width, height));
        let image = encode_image(
            resized.as_ref().unwrap_or(&source),
            Format::Jpeg,
            ImageMetadata {
                icc_profile: None,
                exif: None,
            },
        )?;
        if image.bytes.len() <= max_bytes {
            cache_image(key, image.clone());
            return Ok(image);
        }
        let scale = (max_bytes as f64 / image.bytes.len() as f64).sqrt();
        let next = (
            floored_dimension(f64::from(width) * scale),
            floored_dimension(f64::from(height) * scale),
        );
        if next == (width, height) {
            return Err(ImagePreparationError::ImageTooLarge {
                representation: "encoded image",
                size: image.bytes.len(),
                max: max_bytes,
            });
        }
        (width, height) = next;
    }
}

fn is_remote_image_url(image_url: &str) -> bool {
    image_url.split_once(':').is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    })
}

fn is_data_url(image_url: &str) -> bool {
    image_url
        .get(..DATA_URL_PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(DATA_URL_PREFIX))
}

fn decode_data_url(
    image_url: &str,
    max_input_bytes: usize,
) -> Result<Vec<u8>, ImagePreparationError> {
    let rest = image_url
        .get(..DATA_URL_PREFIX.len())
        .filter(|prefix| prefix.eq_ignore_ascii_case(DATA_URL_PREFIX))
        .and_then(|_| image_url.get(DATA_URL_PREFIX.len()..))
        .ok_or_else(|| ImagePreparationError::Processing("missing data: prefix".to_owned()))?;
    let (metadata, encoded) = rest.split_once(',').ok_or_else(|| {
        ImagePreparationError::Processing("data URL is missing a comma separator".to_owned())
    })?;
    if !metadata
        .split(';')
        .any(|part| part.eq_ignore_ascii_case("base64"))
    {
        return Err(ImagePreparationError::Processing(
            "only base64 data URLs are supported".to_owned(),
        ));
    }
    decode_base64(encoded, max_input_bytes)
}

fn decode_base64(encoded: &str, max_input_bytes: usize) -> Result<Vec<u8>, ImagePreparationError> {
    if encoded.len() > max_input_bytes {
        return Err(ImagePreparationError::ImageTooLarge {
            representation: "base64 payload",
            size: encoded.len(),
            max: max_input_bytes,
        });
    }
    let bytes = STANDARD.decode(encoded).map_err(|_| {
        ImagePreparationError::Processing(format!("invalid base64 payload: {BASE64_ERROR}"))
    })?;
    if bytes.len() > max_input_bytes {
        return Err(ImagePreparationError::ImageTooLarge {
            representation: "decoded input",
            size: bytes.len(),
            max: max_input_bytes,
        });
    }
    Ok(bytes)
}

fn load_for_prompt_bytes(
    path: &Path,
    mut file_bytes: Vec<u8>,
    limits: PromptImageResizeLimits,
) -> Result<EncodedImage, ImagePreparationError> {
    let key = ImageCacheKey {
        digest: Sha1::digest(&file_bytes),
        limits,
        max_bytes: None,
    };
    if let Some(image) = cached_image(&key) {
        return Ok(image);
    }

    let guessed_format = guess_format(&file_bytes)
        .ok_or_else(|| ImagePreparationError::UnknownFormat(path.to_owned()))?;
    let preserved_format = match guessed_format {
        Format::Png | Format::Jpeg | Format::WebP => Some(guessed_format),
        _ => None,
    };
    if let Some(format) = preserved_format
        && let Some(&(width, height)) = IMAGE_CACHE.load().sizes.get(&key.digest)
        && prompt_image_output_dimensions_for_limits(width, height, limits) == (width, height)
    {
        return Ok(EncodedImage {
            bytes: file_bytes.into(),
            mime: format_to_mime(format),
        });
    }
    let gif_icc_profile = if guessed_format == Format::Gif {
        let profile = metadata::gif_icc(&file_bytes);
        metadata::normalize_gif_header(&mut file_bytes)?;
        profile
    } else {
        None
    };
    let (dynamic, metadata) = if let Some(dynamic) = pam::decode_alpha(&file_bytes)? {
        (
            dynamic,
            ImageMetadata {
                icc_profile: None,
                exif: None,
            },
        )
    } else {
        let decode_error = |error: DecodeError| {
            ImagePreparationError::Processing(format!(
                "unable to decode image at `{}`: {error}",
                path.display()
            ))
        };
        let Decoded {
            image,
            icc_profile,
            exif,
        } = decode_prompt(&file_bytes, guessed_format, decode_error)?;
        let metadata = ImageMetadata {
            icc_profile: icc_profile
                .or(gif_icc_profile)
                .filter(|profile| profile.get(16..20) == Some(b"RGB ")),
            exif: exif.or_else(|| {
                (guessed_format == Format::Png)
                    .then(|| metadata::png_exif(&file_bytes))
                    .flatten()
            }),
        };
        (image, metadata)
    };
    let (width, height) = (dynamic.width(), dynamic.height());
    if preserved_format.is_some() {
        remember_size(key.digest, (width, height));
    }
    let (target_width, target_height) =
        prompt_image_output_dimensions_for_limits(width, height, limits);

    let image = if (target_width, target_height) == (width, height) {
        if let Some(format) = preserved_format {
            EncodedImage {
                bytes: file_bytes.into(),
                mime: format_to_mime(format),
            }
        } else {
            encode_image(&dynamic, Format::Png, metadata)?
        }
    } else {
        let resized = lanczos3(&dynamic, target_width, target_height);
        drop(dynamic);
        encode_image(&resized, preserved_format.unwrap_or(Format::Png), metadata)?
    };

    cache_image(key, image.clone());
    Ok(image)
}

pub fn parse_image_detail(value: Option<&str>) -> Result<ImageDetail, String> {
    match value {
        None | Some("high") => Ok(ImageDetail::High),
        Some("original") => Ok(ImageDetail::Original),
        Some(value) => Err(format!(
            "invalid image detail `{value}`: expected `high` or `original`"
        )),
    }
}

const fn detail_limits(detail: ImageDetail) -> PromptImageResizeLimits {
    match detail {
        ImageDetail::Auto | ImageDetail::Low | ImageDetail::High => HIGH_DETAIL_LIMITS,
        ImageDetail::Original => ORIGINAL_DETAIL_LIMITS,
    }
}

pub fn load_for_prompt_data_url(
    path: &Path,
    file_bytes: Vec<u8>,
    detail: ImageDetail,
) -> Result<String, String> {
    load_for_prompt_encoded(path, file_bytes, detail).map(EncodedImage::into_data_url)
}

pub fn load_for_prompt_encoded(
    path: &Path,
    file_bytes: Vec<u8>,
    detail: ImageDetail,
) -> Result<EncodedImage, String> {
    load_for_prompt_bytes(path, file_bytes, detail_limits(detail))
        .map_err(|error| error.to_string())
}

#[derive(Clone, Copy)]
pub struct ImageBounds {
    pub max_edge: u32,
    pub max_bytes: usize,
}

impl ImageBounds {
    pub fn load(
        self,
        path: &Path,
        bytes: Vec<u8>,
        detail: ImageDetail,
    ) -> Result<EncodedImage, String> {
        let mut limits = detail_limits(detail);
        limits.max_dimension = limits.max_dimension.min(self.max_edge);
        let image =
            load_for_prompt_bytes(path, bytes, limits).map_err(|error| error.to_string())?;
        if image.bytes.len() <= self.max_bytes {
            return Ok(image);
        }
        bound_bytes(image.bytes.to_vec(), self.max_bytes).map_err(|error| error.to_string())
    }
}

#[cfg(not(target_family = "wasm"))]
async fn prepare<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    nanocode_platform::spawn_blocking(work)
        .await
        .map_err(|error| error.to_string())?
}

#[cfg(target_family = "wasm")]
fn prepare<T>(work: impl FnOnce() -> Result<T, String>) -> std::future::Ready<Result<T, String>> {
    std::future::ready(work())
}

pub async fn prepare_file(
    path: &Path,
    bytes: Vec<u8>,
    detail: ImageDetail,
    bounds: Option<ImageBounds>,
) -> Result<EncodedImage, String> {
    let path = path.to_owned();
    prepare(move || match bounds {
        Some(bounds) => bounds.load(&path, bytes, detail),
        None => load_for_prompt_encoded(&path, bytes, detail),
    })
    .await
}

pub async fn prepare_data_url(mut url: String, detail: ImageDetail) -> Result<String, String> {
    prepare(move || match prepare_image(&mut url, detail) {
        Ok(()) | Err(ImagePreparationError::UnknownFormat(_)) => Ok(url),
        Err(error) => Err(error.to_string()),
    })
    .await
}

pub async fn prepare_prompt_images(input: &mut PromptInput) -> bool {
    let PromptInput::Content(items) = input else {
        return false;
    };
    let mut prepared = false;
    for item in items {
        let (url, detail) = match item {
            UserInput::Image { image_url, detail } if is_data_url(image_url) => {
                (image_url, detail.unwrap_or(ImageDetail::High))
            }
            UserInput::File { file_data, .. }
                if file_data
                    .get(..IMAGE_URL_PREFIX.len())
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case(IMAGE_URL_PREFIX)) =>
            {
                (file_data, ImageDetail::High)
            }
            _ => continue,
        };
        prepared = true;
        match prepare_data_url(std::mem::take(url), detail).await {
            Ok(prepared) => *url = prepared,
            Err(error) => {
                nanocode_trace::warn!(%error, "failed to prepare prompt image");
                *item = UserInput::Text {
                    text: IMAGE_PROCESSING_ERROR_PLACEHOLDER.to_owned(),
                };
            }
        }
    }
    prepared
}

fn prompt_image_output_dimensions_for_limits(
    width: u32,
    height: u32,
    limits: PromptImageResizeLimits,
) -> (u32, u32) {
    let width = width.max(1);
    let height = height.max(1);
    if prompt_image_dimensions_fit(width, height, limits) {
        return (width, height);
    }

    let max_dimension_scale =
        (f64::from(limits.max_dimension) / f64::from(width.max(height))).min(1.0);
    let width = rounded_dimension(f64::from(width) * max_dimension_scale);
    let height = rounded_dimension(f64::from(height) * max_dimension_scale);
    if prompt_image_dimensions_fit(width, height, limits) {
        return (width, height);
    }

    let width_f64 = f64::from(width);
    let height_f64 = f64::from(height);
    let patch_size = f64::from(PROMPT_IMAGE_PATCH_SIZE);
    let mut scale =
        (patch_size * patch_size * f64::from(limits.max_patches) / width_f64 / height_f64).sqrt();
    let scaled_patches_wide = width_f64 * scale / patch_size;
    let scaled_patches_high = height_f64 * scale / patch_size;
    scale *= (scaled_patches_wide.floor() / scaled_patches_wide)
        .min(scaled_patches_high.floor() / scaled_patches_high);

    (
        floored_dimension(width_f64 * scale),
        floored_dimension(height_f64 * scale),
    )
}

fn prompt_image_dimensions_fit(width: u32, height: u32, limits: PromptImageResizeLimits) -> bool {
    let patches_wide = width.div_ceil(PROMPT_IMAGE_PATCH_SIZE);
    let patches_high = height.div_ceil(PROMPT_IMAGE_PATCH_SIZE);
    let patch_count = u64::from(patches_wide) * u64::from(patches_high);
    width <= limits.max_dimension
        && height <= limits.max_dimension
        && patch_count <= u64::from(limits.max_patches)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn rounded_dimension(value: f64) -> u32 {
    (value.round() as u32).max(1)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn floored_dimension(value: f64) -> u32 {
    (value.floor() as u32).max(1)
}

fn encode_image(
    image: &Image,
    preferred_format: Format,
    metadata: ImageMetadata,
) -> Result<EncodedImage, ImagePreparationError> {
    let target_format = match preferred_format {
        Format::Jpeg => Format::Jpeg,
        Format::WebP => Format::WebP,
        _ => Format::Png,
    };
    let converted = match (target_format, image.pixels()) {
        (Format::Png, Pixels::Rgb8(_) | Pixels::Rgba8(_)) | (Format::Jpeg | Format::WebP, _) => {
            None
        }
        (_, _) => {
            let (pixels, layout) = image.rgb_or_rgba8();
            let pixels = match layout {
                RgbLayout::Rgb => Pixels::Rgb8(pixels.into_owned()),
                RgbLayout::Rgba => Pixels::Rgba8(pixels.into_owned()),
            };
            Image::new(image.width(), image.height(), pixels)
        }
    };
    let bytes = encode(Encoding {
        exif: metadata.exif.as_deref(),
        format: target_format,
        icc_profile: metadata.icc_profile.as_deref(),
        image: converted.as_ref().unwrap_or(image),
        quality: JPEG_QUALITY,
    })
    .map_err(ImagePreparationError::Processing)?;
    if target_format == Format::Png && bytes.len() > PNG_KEEP_MAX_BYTES {
        let flattened = flatten(image).map_err(ImagePreparationError::Processing)?;
        let jpeg = encode_jpeg(&flattened).map_err(ImagePreparationError::Processing)?;
        if jpeg.len() < bytes.len() {
            return Ok(EncodedImage {
                bytes: jpeg.into(),
                mime: "image/jpeg",
            });
        }
    }
    Ok(EncodedImage {
        bytes: bytes.into(),
        mime: format_to_mime(target_format),
    })
}

pub fn encode_png(image: &Image) -> Vec<u8> {
    encode(Encoding {
        exif: None,
        format: Format::Png,
        icc_profile: None,
        image,
        quality: JPEG_QUALITY,
    })
    .unwrap_or_default()
}

const fn format_to_mime(format: Format) -> &'static str {
    match format {
        Format::Jpeg => "image/jpeg",
        Format::WebP => "image/webp",
        _ => "image/png",
    }
}

pub fn fit_data_url(url: &str, max_bytes: usize) -> Result<String, String> {
    if url.len() <= max_bytes {
        return Ok(url.to_owned());
    }
    let bytes =
        decode_data_url(url, MAX_PROMPT_IMAGE_INPUT_BYTES).map_err(|error| error.to_string())?;
    let format = guess_format(&bytes).ok_or_else(|| DecodeError::UnknownFormat.to_string())?;
    let image = decode_prompt(&bytes, format, |error| {
        ImagePreparationError::Processing(error.to_string())
    })
    .map_err(|error| error.to_string())?
    .image;
    drop(bytes);
    let full = flatten(&image)?;
    let (full_width, full_height) = (full.width(), full.height());
    drop(image);
    let (mut width, mut height) = (full_width, full_height);
    loop {
        let jpeg = if (width, height) == (full_width, full_height) {
            encode_jpeg(&full)
        } else {
            encode_jpeg(&thumbnail(&full, width, height))
        }?;
        let fitted = encode_data_url("image/jpeg", &jpeg);
        if fitted.len() <= max_bytes {
            return Ok(fitted);
        }
        if (width, height) == (1, 1) {
            return Err(format!(
                "a 1x1 JPEG data URL of {} bytes exceeds {max_bytes} bytes",
                fitted.len()
            ));
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = (max_bytes as f64 / fitted.len() as f64).sqrt();
        let next = (
            floored_dimension(f64::from(width) * scale),
            floored_dimension(f64::from(height) * scale),
        );
        (width, height) = if next == (width, height) {
            (
                width.saturating_sub(1).max(1),
                height.saturating_sub(1).max(1),
            )
        } else {
            next
        };
    }
}

fn flatten(image: &Image) -> Result<Image, String> {
    let rgb: Vec<u8> = image
        .to_rgba8()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| {
            let alpha = u16::from(pixel[3]);
            [0, 1, 2].map(|channel| {
                ((u16::from(pixel[channel]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
            })
        })
        .collect();
    Image::new(image.width(), image.height(), Pixels::Rgb8(rgb))
        .ok_or_else(|| "decoded image has inconsistent dimensions".to_owned())
}

fn encode_jpeg(image: &Image) -> Result<Vec<u8>, String> {
    encode(Encoding {
        exif: None,
        format: Format::Jpeg,
        icc_profile: None,
        image,
        quality: JPEG_QUALITY,
    })
}
