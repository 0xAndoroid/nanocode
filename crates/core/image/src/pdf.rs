use std::path::Path;

use nanocode_sys::base64::STANDARD;
use nanocode_types_core::FileDetail;

pub const MAX_PDF_RAW_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_PDF_DATA_URL_BYTES: usize = 50 * 1024 * 1024;
pub const MAX_REQUEST_PDF_BYTES: u64 = 50 * 1024 * 1024;
const PDF_HEADER_SCAN_BYTES: usize = 1024;
const MAX_FILENAME_CHARS: usize = 128;
pub const DEFAULT_PDF_FILENAME: &str = "document.pdf";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PdfInfo {
    pub raw_bytes: u64,
    pub estimated_pages: Option<usize>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadedPdf {
    pub file_data: String,
    pub filename: String,
    pub info: PdfInfo,
}

pub fn validate_pdf_bytes(bytes: &[u8]) -> Result<PdfInfo, String> {
    if bytes.is_empty() {
        return Err("PDF file is empty".to_owned());
    }
    if bytes.len() > MAX_PDF_RAW_BYTES {
        return Err(format!(
            "PDF size {} bytes exceeds the {MAX_PDF_RAW_BYTES}-byte inline limit",
            bytes.len()
        ));
    }
    let header_end = bytes.len().min(PDF_HEADER_SCAN_BYTES);
    let has_magic = bytes[..header_end]
        .windows(5)
        .any(|window| window == b"%PDF-");
    if !has_magic {
        return Err("file does not have a valid %PDF- header".to_owned());
    }
    Ok(PdfInfo {
        raw_bytes: bytes.len() as u64,
        estimated_pages: estimate_pdf_pages(bytes),
    })
}

pub fn validate_pdf_data_url(url: &str) -> Result<PdfInfo, String> {
    if url.len() > MAX_PDF_DATA_URL_BYTES {
        return Err(format!(
            "PDF data URL length {} bytes exceeds the {MAX_PDF_DATA_URL_BYTES}-byte inline limit",
            url.len()
        ));
    }
    let Some((mime, data)) = split_pdf_data_url(url) else {
        if url
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
            || url
                .get(..8)
                .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
        {
            return Err("remote file URLs are not supported; pass a base64 data URL".to_owned());
        }
        return Err("expected a base64 data URL with MIME type application/pdf".to_owned());
    };
    if !is_pdf_mime(mime) {
        return Err(format!(
            "unsupported file media type `{mime}`; only application/pdf is supported"
        ));
    }
    if data.is_empty() {
        return Err("PDF data URL has empty base64 payload".to_owned());
    }
    let decoded_upper_bound = (data.len() / 4).saturating_mul(3);
    if decoded_upper_bound > MAX_PDF_RAW_BYTES + 3 {
        return Err(format!(
            "PDF payload exceeds the {MAX_PDF_RAW_BYTES}-byte inline limit"
        ));
    }
    let bytes = STANDARD
        .decode(data.as_bytes())
        .map_err(|_| "malformed base64 data in PDF data URL".to_owned())?;
    validate_pdf_bytes(&bytes)
}

#[must_use]
pub fn canonicalize_pdf_data_url(url: &str) -> Option<String> {
    let (mime, data) = split_pdf_data_url(url)?;
    if !is_pdf_mime(mime) {
        return None;
    }
    let canonical_prefix = "data:application/pdf;base64,";
    if url.starts_with(canonical_prefix) {
        return None;
    }
    let mut out = String::with_capacity(canonical_prefix.len() + data.len());
    out.push_str(canonical_prefix);
    out.push_str(data);
    Some(out)
}

#[must_use]
pub fn sanitize_pdf_filename(name: &str) -> String {
    let basename = name.rsplit(['/', '\\']).next().unwrap_or(name).trim();
    let cleaned: String = basename
        .chars()
        .filter(|ch| !ch.is_control())
        .take(MAX_FILENAME_CHARS)
        .collect();
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        DEFAULT_PDF_FILENAME.to_owned()
    } else {
        cleaned.to_owned()
    }
}

pub fn load_pdf_for_prompt(path: &Path, bytes: &[u8]) -> Result<LoadedPdf, String> {
    let info = validate_pdf_bytes(bytes)?;
    let file_data = crate::encode_data_url("application/pdf", bytes);
    if file_data.len() > MAX_PDF_DATA_URL_BYTES {
        return Err(format!(
            "encoded PDF data URL ({} bytes) exceeds the {MAX_PDF_DATA_URL_BYTES}-byte inline limit",
            file_data.len()
        ));
    }
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .map_or_else(|| DEFAULT_PDF_FILENAME.to_owned(), sanitize_pdf_filename);
    Ok(LoadedPdf {
        file_data,
        filename,
        info,
    })
}

#[must_use]
pub fn estimate_pdf_token_count(file_data: &str, detail: Option<FileDetail>) -> usize {
    let per_page_tokens = match detail.unwrap_or_default() {
        FileDetail::Low => 600,
        FileDetail::Auto | FileDetail::High => 1_500,
    };
    if let Ok(info) = validate_pdf_data_url(file_data) {
        if let Some(pages) = info.estimated_pages {
            return pages.saturating_mul(per_page_tokens).max(per_page_tokens);
        }
        let approx_pages =
            (usize::try_from(info.raw_bytes).unwrap_or(usize::MAX) / (64 * 1024)).max(1);
        return approx_pages.saturating_mul(per_page_tokens);
    }
    per_page_tokens
}

const fn is_pdf_mime(mime: &str) -> bool {
    mime.eq_ignore_ascii_case("application/pdf") || mime.eq_ignore_ascii_case("application/x-pdf")
}

fn split_pdf_data_url(url: &str) -> Option<(&str, &str)> {
    if !url.get(..5)?.eq_ignore_ascii_case("data:") {
        return None;
    }
    let rest = &url[5..];
    let (header, data) = rest.split_once(',')?;
    let mut parts = header.split(';');
    let mime = parts.next()?.trim();
    if mime.is_empty() {
        return None;
    }
    let is_base64 = parts.any(|param| param.trim().eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return None;
    }
    Some((mime, data))
}

fn estimate_pdf_pages(bytes: &[u8]) -> Option<usize> {
    let mut count = 0usize;
    let needle = b"/Type";
    let mut idx = 0usize;
    while idx + needle.len() < bytes.len() {
        let Some(pos) = bytes[idx..].windows(needle.len()).position(|w| w == needle) else {
            break;
        };
        let mut cursor = idx + pos + needle.len();
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if bytes[cursor..].starts_with(b"/Page") {
            let after = cursor + 5;
            let is_exact_page = after >= bytes.len() || !bytes[after].is_ascii_alphabetic();
            if is_exact_page {
                count = count.saturating_add(1);
            }
        }
        idx = cursor.max(idx + pos + 1);
    }
    (count > 0).then_some(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL_PDF: &[u8] = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n3 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n%%EOF\n";

    #[test]
    fn validates_minimal_pdf_and_counts_pages() {
        let loaded = load_pdf_for_prompt(Path::new("/tmp/report.pdf"), MINIMAL_PDF)
            .expect("minimal pdf should load");
        assert_eq!(loaded.filename, "report.pdf");
        assert_eq!(loaded.info.raw_bytes, MINIMAL_PDF.len() as u64);
        assert_eq!(loaded.info.estimated_pages, Some(1));
        assert!(loaded.file_data.starts_with("data:application/pdf;base64,"));
        let validated = validate_pdf_data_url(&loaded.file_data).expect("data url validates");
        assert_eq!(validated, loaded.info);
        assert_eq!(canonicalize_pdf_data_url(&loaded.file_data), None);
    }

    #[test]
    fn canonicalizes_alias_pdf_mime_and_rejects_invalid_inputs() {
        let mut encoded = String::new();
        STANDARD.encode_string(MINIMAL_PDF, &mut encoded);
        let alias = format!("data:application/x-pdf;base64,{encoded}");
        validate_pdf_data_url(&alias).expect("alias mime validates");
        let canonical = canonicalize_pdf_data_url(&alias).expect("alias canonicalizes");
        assert!(canonical.starts_with("data:application/pdf;base64,"));

        assert!(validate_pdf_data_url("https://example.com/a.pdf").is_err());
        assert!(validate_pdf_data_url("data:text/plain;base64,SGVsbG8=").is_err());
        assert!(validate_pdf_bytes(b"not a pdf").is_err());
        assert!(validate_pdf_bytes(b"").is_err());
    }

    #[test]
    fn sanitizes_filename_against_paths_and_control_chars() {
        assert_eq!(
            sanitize_pdf_filename("../../evil\nname.pdf"),
            "evilname.pdf"
        );
        assert_eq!(sanitize_pdf_filename("   "), "document.pdf");
    }
}
