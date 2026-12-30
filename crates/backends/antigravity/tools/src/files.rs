use nanocode_process_contracts::{FileHost, ProcessFuture};
use std::io::Write;
use std::path::Path;

pub const MAX_LINES: usize = 800;
pub const MAX_BYTES: usize = 46_080;
pub const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
pub const MAX_PDF_BYTES: usize = 20 * 1024 * 1024;
const BMP_HEADER_BYTES: usize = 14;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FileContent {
    Text(String),
    Image { mime: &'static str, bytes: Vec<u8> },
    Pdf(Vec<u8>),
}

enum Classified {
    Image(FileContent),
    Text(Vec<u8>),
}

fn is_binary(bytes: &[u8]) -> bool {
    bytes.contains(&0) || std::str::from_utf8(bytes).is_err()
}

fn image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.get(..4) == Some(b"RIFF".as_slice()) && bytes.get(8..12) == Some(b"WEBP".as_slice()) {
        return Some("image/webp");
    }
    if bytes.len() >= BMP_HEADER_BYTES && bytes.starts_with(b"BM") {
        return Some("image/bmp");
    }
    None
}

fn has_extension(path: &Path, candidates: &[&str]) -> bool {
    let Some(extension) = path.extension().and_then(|ext| ext.to_str()) else {
        return false;
    };
    candidates
        .iter()
        .any(|candidate| extension.eq_ignore_ascii_case(candidate))
}

enum UnsupportedMedia {
    Image,
    Audio,
    Video,
}

fn ftyp_media_kind(bytes: &[u8]) -> Option<UnsupportedMedia> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    match &bytes[8..12] {
        b"avif" | b"avis" | b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"mif1"
        | b"msf1" => Some(UnsupportedMedia::Image),
        b"M4A " | b"M4B " => Some(UnsupportedMedia::Audio),
        _ => Some(UnsupportedMedia::Video),
    }
}

fn unsupported_media_kind(path: &Path, bytes: &[u8]) -> Option<UnsupportedMedia> {
    if let Some(kind) = ftyp_media_kind(bytes) {
        return Some(kind);
    }
    if bytes.starts_with(b"ID3")
        || bytes.starts_with(b"OggS")
        || bytes.starts_with(b"fLaC")
        || (bytes.get(..4) == Some(b"RIFF".as_slice())
            && bytes.get(8..12) == Some(b"WAVE".as_slice()))
        || has_extension(
            path,
            &[
                "mp3", "wav", "ogg", "flac", "aac", "m4a", "wma", "aiff", "opus",
            ],
        )
    {
        return Some(UnsupportedMedia::Audio);
    }
    if bytes.starts_with(b"\x1A\x45\xDF\xA3")
        || (bytes.get(..4) == Some(b"RIFF".as_slice())
            && bytes.get(8..12) == Some(b"AVI ".as_slice()))
        || has_extension(
            path,
            &[
                "mp4", "webm", "mov", "mkv", "avi", "m4v", "mpeg", "mpg", "wmv", "flv",
            ],
        )
    {
        return Some(UnsupportedMedia::Video);
    }
    None
}

fn classify_image(path: &Path, bytes: Vec<u8>) -> Result<Classified, String> {
    assert!(!bytes.is_empty());
    if !is_binary(&bytes) {
        return Ok(Classified::Text(bytes));
    }
    let Some(mime) = image_mime(&bytes) else {
        if has_extension(path, &["png", "jpg", "jpeg", "gif", "webp", "bmp"]) {
            return Err(format!(
                "file {:?} ({} bytes) cannot be read: unsupported or corrupt image",
                path.display(),
                bytes.len()
            ));
        }
        if let Some(kind) = unsupported_media_kind(path, &bytes) {
            let reason = match kind {
                UnsupportedMedia::Image => "unsupported or corrupt image",
                UnsupportedMedia::Audio => "audio files are not supported by read_file",
                UnsupportedMedia::Video => "video files are not supported by read_file",
            };
            return Err(format!(
                "file {:?} ({} bytes) cannot be read: {reason}",
                path.display(),
                bytes.len()
            ));
        }
        return Ok(Classified::Text(bytes));
    };
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "cannot read {:?}: file size ({} bytes) exceeds the {MAX_IMAGE_BYTES}-byte image limit",
            path.display(),
            bytes.len()
        ));
    }
    Ok(Classified::Image(FileContent::Image { mime, bytes }))
}

fn pdf(path: &Path, bytes: Vec<u8>) -> Result<FileContent, String> {
    if bytes.len() > MAX_PDF_BYTES {
        return Err(format!(
            "cannot read {:?}: file size ({} bytes) exceeds the {MAX_PDF_BYTES}-byte PDF limit",
            path.display(),
            bytes.len()
        ));
    }
    Ok(FileContent::Pdf(bytes))
}

fn absolute(path: &str) -> Result<&Path, String> {
    let candidate = Path::new(path);
    match candidate.has_root() {
        true => Ok(candidate),
        false => Err(format!(
            "declaring permissions: failed to parse path: {path} must be an absolute path: path is not absolute"
        )),
    }
}

pub(crate) async fn read_file(
    context: &nanocode_process_contracts::SessionContext,
    files: &dyn FileHost,
    file: &Path,
    range: (Option<i64>, Option<i64>),
    offset: Option<i64>,
    detail: Option<&str>,
    allow_spill: bool,
) -> Result<FileContent, String> {
    let (start, end) = range;
    if let Some(start) = start
        && start < 1
    {
        return Err(format!("invalid StartLine {start}: must be at least 1"));
    }
    if let Some(end) = end
        && end < 1
    {
        return Err(format!("invalid EndLine {end}: must be at least 1"));
    }
    if let (Some(start), Some(end)) = (start, end)
        && start > end
    {
        return Err(format!(
            "invalid line range: StartLine {start} is greater than EndLine {end}"
        ));
    }
    if let Some(offset) = offset
        && offset < 0
    {
        return Err(format!("invalid ByteOffset {offset}: must be non-negative"));
    }
    let bytes = files
        .read_bytes(file)
        .await?
        .ok_or_else(|| "file does not exist".to_owned())?;
    let bytes = if bytes.is_empty() {
        bytes
    } else if bytes.starts_with(b"%PDF-") {
        if start.is_some() || end.is_some() || offset.is_some() {
            return Err("StartLine, EndLine and ByteOffset only apply to text files".to_owned());
        }
        if detail.is_some() {
            return Err("Detail is only applicable to image files".into());
        }
        return pdf(file, bytes);
    } else {
        match classify_image(file, bytes)? {
            Classified::Image(image) => return Ok(image),
            Classified::Text(bytes) => bytes,
        }
    };
    if detail.is_some() {
        return Err("Detail is only applicable to image files".into());
    }
    Ok(FileContent::Text(render_text(
        context,
        &bytes,
        start,
        end,
        offset,
        allow_spill,
    )))
}

fn render_text(
    context: &nanocode_process_contracts::SessionContext,
    bytes: &[u8],
    start: Option<i64>,
    end: Option<i64>,
    offset: Option<i64>,
    allow_spill: bool,
) -> String {
    if bytes.is_empty() {
        return "File is empty".to_owned();
    }
    let text = String::from_utf8_lossy(bytes);
    let trailing = text.ends_with('\n');
    let mut lines = text.split('\n').collect::<Vec<_>>();
    if trailing {
        lines.pop();
    }
    let total = lines.len();
    let first = usize::try_from(start.unwrap_or(1))
        .unwrap_or(1)
        .clamp(1, total);
    let requested = end.map_or(total, |end| usize::try_from(end).unwrap_or(total));
    let limit = context.settings.file_read_bytes(MAX_BYTES);
    let requested = requested.min(total).max(first);
    let last = requested.min(first + MAX_LINES - 1);
    let mut rendered = String::new();
    for (index, line) in lines.iter().enumerate().take(last).skip(first - 1) {
        rendered.push_str(&format!("{}: {}\n", index + 1, line.trim_end_matches('\r')));
    }
    let skip = usize::try_from(offset.unwrap_or(0)).unwrap_or(0);
    #[cfg(not(target_family = "wasm"))]
    let (mut rendered, spill) = nanocode_process::SpillOutput::prepare_file_with_spill(
        context,
        rendered,
        skip,
        allow_spill,
    );
    let size = rendered.len();
    let from = rendered.floor_char_boundary(skip);
    let to = rendered.floor_char_boundary(from + limit);
    let mut out = if from == 0 && to == size {
        rendered.pop();
        let mut out = format!("Showing lines {first}-{last} of {total}\n{rendered}");
        if !trailing && last == total {
            out.push_str("\n(no newline at end of file)");
        }
        out
    } else {
        let mut out = format!(
            "Partial read (lines {first}-{last} of {total}). Showing bytes {from}-{to} of {size} in this line range"
        );
        if to < size {
            out.push_str(&format!(", truncated at the {limit}-byte limit. "));
            if to == from {
                out.push_str("The next character does not fit. Use a larger byte limit");
            } else {
                out.push_str(&format!(
                    "To read the rest of this line range, call this tool again with the same StartLine and EndLine and ByteOffset={to}"
                ));
            }
        }
        out.push_str(".\n");
        out.push_str(&rendered[from..to]);
        out
    };
    if last < requested {
        out.push_str(&format!(
            "\n[Truncated at the {MAX_LINES}-line limit. After this range, use StartLine={} with ByteOffset=0 to continue.]",
            last + 1
        ));
    }
    #[cfg(not(target_family = "wasm"))]
    if let Some(note) = spill {
        out.push_str("\n\n");
        out.push_str(&note);
    }
    out
}

pub async fn write_file(
    files: &dyn FileHost,
    path: &str,
    content: &str,
    overwrite: bool,
    append: bool,
) -> Result<String, String> {
    let file = absolute(path)?;
    if overwrite && append {
        return Err("Overwrite and Append cannot both be true".to_owned());
    }
    let existing = files.read_bytes(file).await;
    if !matches!(existing, Ok(None)) && !overwrite && !append {
        return Err(format!(
            "{path} already exists. To overwrite it, retry with Overwrite=true. To edit it, view its contents first and use a code edit tool. Otherwise, choose a different file name"
        ));
    }
    match (append, existing) {
        (true, Ok(Some(mut bytes))) => {
            bytes.extend_from_slice(content.as_bytes());
            files.write_bytes(file, &bytes).await?;
        }
        (true, Err(error)) => return Err(error),
        _ => files.write(file, content).await?,
    }
    Ok("Created file.".to_owned())
}

pub async fn edit_file(
    files: &dyn FileHost,
    path: &str,
    target: &str,
    replacement: &str,
) -> Result<String, String> {
    let file = absolute(path)?;
    let Ok(Some(text)) = files.read(file).await else {
        return Err(format!(
            "{path} does not exist; the file may have been moved, renamed, or deleted"
        ));
    };
    let count = match target.is_empty() {
        true => 0,
        false => text.matches(target).count(),
    };
    let Some(first) = text.find(target).filter(|_| count > 0) else {
        return Err("target content not found in the file; the Target must exactly match existing file text, including whitespace".to_owned());
    };
    let line = text[..first].matches('\n').count() + 1;
    files
        .write(file, &text.replace(target, replacement))
        .await?;
    let noun = match count {
        1 => "replacement",
        _ => "replacements",
    };
    Ok(format!(
        "Made {count} {noun} in {path} starting at line {line} (+{}/-{} lines).",
        replacement.lines().count(),
        target.lines().count()
    ))
}

pub struct LocalFiles;

fn local(path: &Path) -> Result<Option<Vec<u8>>, String> {
    match std::fs::metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.to_string()),
        Ok(metadata) if metadata.is_dir() => Err("path is a directory, not a file".to_owned()),
        Ok(_) => std::fs::read(path)
            .map(Some)
            .map_err(|error| error.to_string()),
    }
}

fn store(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    std::fs::write(path, bytes).map_err(|error| error.to_string())
}

fn extend(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(bytes))
        .map_err(|error| error.to_string())
}

impl FileHost for LocalFiles {
    fn read<'a>(&'a self, path: &'a Path) -> ProcessFuture<'a, Result<Option<String>, String>> {
        Box::pin(async move {
            local(path)?
                .map(|bytes| String::from_utf8(bytes).map_err(|error| error.to_string()))
                .transpose()
        })
    }

    fn write<'a>(
        &'a self,
        path: &'a Path,
        contents: &'a str,
    ) -> ProcessFuture<'a, Result<(), String>> {
        Box::pin(async move { store(path, contents.as_bytes()) })
    }

    fn remove<'a>(&'a self, path: &'a Path) -> ProcessFuture<'a, Result<(), String>> {
        Box::pin(async move { std::fs::remove_file(path).map_err(|error| error.to_string()) })
    }

    fn append<'a>(
        &'a self,
        path: &'a Path,
        contents: &'a str,
    ) -> ProcessFuture<'a, Result<(), String>> {
        Box::pin(async move { extend(path, contents.as_bytes()) })
    }

    fn read_bytes<'a>(
        &'a self,
        path: &'a Path,
    ) -> ProcessFuture<'a, Result<Option<Vec<u8>>, String>> {
        Box::pin(async move { local(path) })
    }

    fn write_bytes<'a>(
        &'a self,
        path: &'a Path,
        bytes: &'a [u8],
    ) -> ProcessFuture<'a, Result<(), String>> {
        Box::pin(async move { store(path, bytes) })
    }
}
