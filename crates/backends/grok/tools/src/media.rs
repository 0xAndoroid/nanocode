use crate::engine::ToolRunOutput;
use crate::path::{lenient_u64, resolve_workspace_path};
use crate::read_file::{detect_image_mime, encode_base64};
use nanocode_process_contracts::FileHost;
use nanocode_sync::Atom;
use serde_json::Value;
use std::collections::BTreeSet;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};

pub const MAX_EDIT_IMAGE_RAW_BYTES: usize = 400 * 1024;
const MAX_REF_IMAGES: usize = 14;
const MAX_REF_KEYFRAMES: usize = 4;
const MAX_REF_VOICES: usize = 3;
const DEFAULT_VIDEO_DURATION: u32 = 6;
const MIN_REF_VIDEO_DURATION: u32 = 1;
const MAX_REF_VIDEO_DURATION: u32 = 15;
const VALID_VIDEO_ASPECT_RATIOS: [&str; 7] = ["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"];

#[cfg(not(target_family = "wasm"))]
pub type MediaFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
#[cfg(target_family = "wasm")]
pub type MediaFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaImage {
    pub data_base64: String,
    pub mime_type: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MediaVideoRequest {
    pub prompt: Option<String>,
    pub duration: Option<u32>,
    pub aspect_ratio: Option<String>,
    pub resolution: String,
    pub image_url: Option<String>,
    pub reference_images: Vec<String>,
    pub reference_voices: Vec<String>,
    pub first_frame: Option<String>,
    pub last_frame: Option<String>,
    pub keyframes: Vec<(String, f32)>,
}

pub trait MediaClient: Send + Sync {
    fn generate_image<'a>(
        &'a self,
        prompt: &'a str,
        aspect_ratio: &'a str,
    ) -> MediaFuture<'a, Result<MediaImage, String>>;

    fn edit_image<'a>(
        &'a self,
        prompt: &'a str,
        image_data_urls: &'a [String],
        aspect_ratio: &'a str,
    ) -> MediaFuture<'a, Result<MediaImage, String>>;

    fn generate_video<'a>(
        &'a self,
        request: &'a MediaVideoRequest,
    ) -> MediaFuture<'a, Result<Vec<u8>, String>>;
}

pub async fn run_image_gen(
    media: &dyn MediaClient,
    files: &dyn FileHost,
    workspace: &Path,
    edited_paths: &Atom<BTreeSet<String>>,
    image_counter: &AtomicU64,
    args: &Value,
) -> Result<ToolRunOutput, String> {
    let prompt = required_non_empty_str(args, "prompt", "image_gen")?;
    let aspect_ratio = args
        .get("aspect_ratio")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("auto");

    let generated = media.generate_image(prompt, aspect_ratio).await?;
    save_image_output(
        files,
        workspace,
        edited_paths,
        image_counter,
        generated,
        "Saved generated image to",
    )
    .await
}

pub async fn run_image_edit(
    media: &dyn MediaClient,
    files: &dyn FileHost,
    workspace: &Path,
    edited_paths: &Atom<BTreeSet<String>>,
    image_counter: &AtomicU64,
    args: &Value,
) -> Result<ToolRunOutput, String> {
    let prompt = required_non_empty_str(args, "prompt", "image_edit")?;
    let raw_images = args
        .get("image")
        .and_then(Value::as_array)
        .ok_or_else(|| "image_edit requires a non-empty image array".to_owned())?;
    if raw_images.is_empty() {
        return Err("image_edit requires a non-empty image array".to_owned());
    }
    let aspect_ratio = args
        .get("aspect_ratio")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("auto");

    let mut image_data_urls = Vec::with_capacity(raw_images.len());
    for entry in raw_images {
        let raw = entry
            .as_str()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| "image_edit image entries must be non-empty strings".to_owned())?;
        let data_url =
            resolve_image_input(files, workspace, raw, Some(MAX_EDIT_IMAGE_RAW_BYTES), false)
                .await?;
        image_data_urls.push(data_url);
    }

    let edited = media
        .edit_image(prompt, &image_data_urls, aspect_ratio)
        .await?;
    save_image_output(
        files,
        workspace,
        edited_paths,
        image_counter,
        edited,
        "Saved edited image to",
    )
    .await
}

pub async fn run_image_to_video(
    media: &dyn MediaClient,
    files: &dyn FileHost,
    workspace: &Path,
    edited_paths: &Atom<BTreeSet<String>>,
    video_counter: &AtomicU64,
    args: &Value,
) -> Result<ToolRunOutput, String> {
    let raw_image = required_non_empty_str(args, "image", "image_to_video")?;
    let prompt = optional_non_empty_str(args, "prompt");
    let duration = parse_image_to_video_duration(args)?;
    let resolution = parse_video_resolution(args)?;
    let image_url = resolve_image_input(files, workspace, raw_image, None, true).await?;

    let request = MediaVideoRequest {
        prompt,
        duration,
        aspect_ratio: None,
        resolution,
        image_url: Some(image_url),
        reference_images: Vec::new(),
        reference_voices: Vec::new(),
        first_frame: None,
        last_frame: None,
        keyframes: Vec::new(),
    };
    let bytes = media.generate_video(&request).await?;
    save_video_output(files, workspace, edited_paths, video_counter, &bytes).await
}

pub async fn run_reference_to_video(
    media: &dyn MediaClient,
    files: &dyn FileHost,
    workspace: &Path,
    edited_paths: &Atom<BTreeSet<String>>,
    video_counter: &AtomicU64,
    args: &Value,
) -> Result<ToolRunOutput, String> {
    let prompt = required_non_empty_str(args, "prompt", "reference_to_video")?.to_owned();
    let aspect_ratio = required_non_empty_str(args, "aspect_ratio", "reference_to_video")?;
    if !VALID_VIDEO_ASPECT_RATIOS.contains(&aspect_ratio) {
        return Err(format!(
            "Invalid aspect_ratio {aspect_ratio:?}: expected one of {}",
            VALID_VIDEO_ASPECT_RATIOS.join(", ")
        ));
    }
    let duration = parse_reference_video_duration(args)?;
    let resolution = parse_video_resolution(args)?;

    let mut reference_images = Vec::new();
    if let Some(raw_images) = args.get("images")
        && !raw_images.is_null()
    {
        let arr = raw_images
            .as_array()
            .ok_or_else(|| "reference_to_video images must be an array".to_owned())?;
        if arr.len() > MAX_REF_IMAGES {
            return Err(format!(
                "reference_to_video accepts at most {MAX_REF_IMAGES} images, got {}",
                arr.len()
            ));
        }
        for entry in arr {
            let raw = entry
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    "reference_to_video images entries must be non-empty strings".to_owned()
                })?;
            reference_images.push(resolve_image_input(files, workspace, raw, None, true).await?);
        }
    }

    let first_frame = match optional_non_empty_str(args, "first_frame") {
        Some(raw) => Some(resolve_image_input(files, workspace, &raw, None, true).await?),
        None => None,
    };
    let last_frame = match optional_non_empty_str(args, "last_frame") {
        Some(raw) => Some(resolve_image_input(files, workspace, &raw, None, true).await?),
        None => None,
    };

    let mut keyframes = Vec::new();
    if let Some(raw_keyframes) = args.get("keyframes")
        && !raw_keyframes.is_null()
    {
        let arr = raw_keyframes
            .as_array()
            .ok_or_else(|| "reference_to_video keyframes must be an array".to_owned())?;
        if arr.len() > MAX_REF_KEYFRAMES {
            return Err(format!(
                "reference_to_video accepts at most {MAX_REF_KEYFRAMES} keyframes, got {}",
                arr.len()
            ));
        }
        let duration_f = duration as f32;
        for entry in arr {
            let obj = entry.as_object().ok_or_else(|| {
                "Each keyframe must be an object with image and timestamp_s".to_owned()
            })?;
            let raw_img = obj
                .get("image")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| "Each keyframe requires a non-empty image".to_owned())?;
            let ts = obj
                .get("timestamp_s")
                .and_then(Value::as_f64)
                .ok_or_else(|| "Each keyframe requires a numeric timestamp_s".to_owned())?;
            let ts_f = ts as f32;
            if !ts_f.is_finite() || ts_f <= 0.0 || ts_f >= duration_f {
                return Err(format!(
                    "Keyframe timestamp_s {ts} must be strictly between 0 and duration ({duration})"
                ));
            }
            let resolved = resolve_image_input(files, workspace, raw_img, None, true).await?;
            keyframes.push((resolved, ts_f));
        }
    }

    let mut reference_voices = Vec::new();
    if let Some(raw_voices) = args.get("voices")
        && !raw_voices.is_null()
    {
        let arr = raw_voices
            .as_array()
            .ok_or_else(|| "reference_to_video voices must be an array".to_owned())?;
        if arr.len() > MAX_REF_VOICES {
            return Err(format!(
                "reference_to_video accepts at most {MAX_REF_VOICES} voices, got {}",
                arr.len()
            ));
        }
        for entry in arr {
            let raw = entry
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    "reference_to_video voices entries must be non-empty strings".to_owned()
                })?;
            reference_voices.push(resolve_voice_input(files, workspace, raw).await?);
        }
    }

    let request = MediaVideoRequest {
        prompt: Some(prompt),
        duration: Some(duration),
        aspect_ratio: Some(aspect_ratio.to_owned()),
        resolution,
        image_url: None,
        reference_images,
        reference_voices,
        first_frame,
        last_frame,
        keyframes,
    };
    let bytes = media.generate_video(&request).await?;
    save_video_output(files, workspace, edited_paths, video_counter, &bytes).await
}

async fn save_image_output(
    files: &dyn FileHost,
    workspace: &Path,
    edited_paths: &Atom<BTreeSet<String>>,
    image_counter: &AtomicU64,
    generated: MediaImage,
    verb_prefix: &str,
) -> Result<ToolRunOutput, String> {
    let bytes = decode_base64(&generated.data_base64)?;
    let (ext, mime) = resolve_image_ext_and_mime(&generated.mime_type, &bytes);
    let n = image_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let rel_path = format!("images/{n}.{ext}");
    let abs_path = workspace.join("images").join(format!("{n}.{ext}"));
    files.write_bytes(&abs_path, &bytes).await?;
    record_edited(edited_paths, &abs_path);
    Ok(ToolRunOutput::Image {
        text: format!("{verb_prefix} {} ({rel_path})", abs_path.display()),
        mime,
        data_base64: generated.data_base64,
    })
}

async fn save_video_output(
    files: &dyn FileHost,
    workspace: &Path,
    edited_paths: &Atom<BTreeSet<String>>,
    video_counter: &AtomicU64,
    bytes: &[u8],
) -> Result<ToolRunOutput, String> {
    let n = video_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let rel_path = format!("videos/{n}.mp4");
    let abs_path = workspace.join("videos").join(format!("{n}.mp4"));
    files.write_bytes(&abs_path, bytes).await?;
    record_edited(edited_paths, &abs_path);
    Ok(ToolRunOutput::Text(format!(
        "Saved generated video to {} ({rel_path}) ({} bytes)",
        abs_path.display(),
        bytes.len()
    )))
}

async fn resolve_image_input(
    files: &dyn FileHost,
    workspace: &Path,
    raw: &str,
    max_raw_bytes: Option<usize>,
    allow_https: bool,
) -> Result<String, String> {
    if raw.starts_with("data:") {
        if !raw.starts_with("data:image/") || !raw.contains(";base64,") {
            return Err("Invalid image data URL: expected data:image/...;base64,...".to_owned());
        }
        if let Some(limit) = max_raw_bytes
            && let Some((_, b64)) = raw.split_once(";base64,")
        {
            let decoded = decode_base64(b64)?;
            if decoded.len() > limit {
                return Err(format!(
                    "Image data URL decodes to {} bytes, exceeding maximum allowed size of {limit} bytes",
                    decoded.len()
                ));
            }
        }
        return Ok(raw.to_owned());
    }
    if allow_https && (raw.starts_with("https://") || raw.starts_with("http://")) {
        return Ok(raw.to_owned());
    }
    let resolved = resolve_workspace_path(workspace, raw);
    let Some(bytes) = files.read_bytes(&resolved).await? else {
        return Err(format!("Image file not found: {}", resolved.display()));
    };
    if let Some(limit) = max_raw_bytes
        && bytes.len() > limit
    {
        return Err(format!(
            "Image file {} is {} bytes, exceeding maximum allowed size of {limit} bytes",
            resolved.display(),
            bytes.len()
        ));
    }
    let mime = detect_image_mime(&bytes)
        .or_else(|| image_mime_from_extension(&resolved))
        .ok_or_else(|| format!("Unsupported image format: {}", resolved.display()))?;
    Ok(format!("data:{mime};base64,{}", encode_base64(&bytes)))
}

async fn resolve_voice_input(
    files: &dyn FileHost,
    workspace: &Path,
    raw: &str,
) -> Result<String, String> {
    if raw.starts_with("data:") || raw.starts_with("https://") || raw.starts_with("http://") {
        return Ok(raw.to_owned());
    }
    let resolved = resolve_workspace_path(workspace, raw);
    let Some(bytes) = files.read_bytes(&resolved).await? else {
        return Err(format!("Voice file not found: {}", resolved.display()));
    };
    let mime = audio_mime_from_extension(&resolved);
    Ok(format!("data:{mime};base64,{}", encode_base64(&bytes)))
}

fn required_non_empty_str<'a>(args: &'a Value, field: &str, tool: &str) -> Result<&'a str, String> {
    args.get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("{tool} requires a non-empty {field}"))
}

fn optional_non_empty_str(args: &Value, field: &str) -> Option<String> {
    args.get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn parse_image_to_video_duration(args: &Value) -> Result<Option<u32>, String> {
    let Some(raw) = args.get("duration") else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let value = lenient_u64(Some(raw))
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| "image_to_video duration must be 6 or 10".to_owned())?;
    if value != 6 && value != 10 {
        return Err(format!(
            "Invalid image_to_video duration {value}: expected 6 or 10"
        ));
    }
    Ok(Some(value))
}

fn parse_reference_video_duration(args: &Value) -> Result<u32, String> {
    let Some(raw) = args.get("duration") else {
        return Ok(DEFAULT_VIDEO_DURATION);
    };
    if raw.is_null() {
        return Ok(DEFAULT_VIDEO_DURATION);
    }
    let value = lenient_u64(Some(raw))
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| {
            format!(
                "reference_to_video duration must be an integer between {MIN_REF_VIDEO_DURATION} and {MAX_REF_VIDEO_DURATION}"
            )
        })?;
    if !(MIN_REF_VIDEO_DURATION..=MAX_REF_VIDEO_DURATION).contains(&value) {
        return Err(format!(
            "Invalid reference_to_video duration {value}: expected {MIN_REF_VIDEO_DURATION}..={MAX_REF_VIDEO_DURATION}"
        ));
    }
    Ok(value)
}

fn parse_video_resolution(args: &Value) -> Result<String, String> {
    let Some(raw) = args.get("resolution_name") else {
        return Ok("480p".to_owned());
    };
    if raw.is_null() {
        return Ok("480p".to_owned());
    }
    let value = raw
        .as_str()
        .map(str::trim)
        .ok_or_else(|| "resolution_name must be \"480p\" or \"720p\"".to_owned())?;
    match value {
        "480p" | "720p" => Ok(value.to_owned()),
        other => Err(format!(
            "Invalid resolution_name {other:?}: expected \"480p\" or \"720p\""
        )),
    }
}

fn resolve_image_ext_and_mime(mime_type: &str, bytes: &[u8]) -> (&'static str, &'static str) {
    let base = mime_type
        .split(';')
        .next()
        .unwrap_or(mime_type)
        .trim()
        .to_ascii_lowercase();
    match base.as_str() {
        "image/png" => ("png", "image/png"),
        "image/webp" => ("webp", "image/webp"),
        "image/gif" => ("gif", "image/gif"),
        "image/jpeg" | "image/jpg" => ("jpg", "image/jpeg"),
        _ => match detect_image_mime(bytes) {
            Some("image/png") => ("png", "image/png"),
            Some("image/webp") => ("webp", "image/webp"),
            Some("image/gif") => ("gif", "image/gif"),
            _ => ("jpg", "image/jpeg"),
        },
    }
}

fn image_mime_from_extension(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}

fn audio_mime_from_extension(path: &Path) -> &'static str {
    let Some(ext) = path.extension().and_then(|value| value.to_str()) else {
        return "application/octet-stream";
    };
    match ext.to_ascii_lowercase().as_str() {
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "ogg" => "audio/ogg",
        "m4a" | "mp4" => "audio/mp4",
        "flac" => "audio/flac",
        "webm" => "audio/webm",
        _ => "application/octet-stream",
    }
}

fn record_edited(edited_paths: &Atom<BTreeSet<String>>, path: &Path) {
    let display = path.display().to_string();
    edited_paths.update(|set| {
        set.insert(display.clone());
    });
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let filtered: Vec<u8> = input
        .bytes()
        .filter(|byte| !byte.is_ascii_whitespace())
        .collect();
    if filtered.is_empty() {
        return Ok(Vec::new());
    }
    if !filtered.len().is_multiple_of(4) {
        return Err("Invalid base64 length".to_owned());
    }
    let mut out = Vec::with_capacity((filtered.len() / 4) * 3);
    for chunk in filtered.as_chunks::<4>().0 {
        let v0 = decode_base64_byte(chunk[0])?;
        let v1 = decode_base64_byte(chunk[1])?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        if pad2 && !pad3 {
            return Err("Invalid base64 padding".to_owned());
        }
        let v2 = if pad2 {
            0
        } else {
            decode_base64_byte(chunk[2])?
        };
        let v3 = if pad3 {
            0
        } else {
            decode_base64_byte(chunk[3])?
        };
        let block =
            (u32::from(v0) << 18) | (u32::from(v1) << 12) | (u32::from(v2) << 6) | u32::from(v3);
        out.push(((block >> 16) & 0xFF) as u8);
        if !pad2 {
            out.push(((block >> 8) & 0xFF) as u8);
        }
        if !pad3 {
            out.push((block & 0xFF) as u8);
        }
    }
    Ok(out)
}

const fn decode_base64_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

fn decode_base64_byte(byte: u8) -> Result<u8, String> {
    decode_base64_nibble(byte).ok_or_else(|| format!("Invalid base64 character: 0x{byte:02x}"))
}
