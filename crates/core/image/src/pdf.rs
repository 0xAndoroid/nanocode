use memchr::memmem;

pub const PDF_PAGE_TEXT_TOKENS: usize = 3_000;

#[must_use]
pub fn pdf_pages(bytes: &[u8]) -> Option<usize> {
    if !bytes.starts_with(b"%PDF-") {
        return None;
    }
    let pages = memmem::find_iter(bytes, b"/Type")
        .filter(|&at| {
            let rest = &bytes[at + b"/Type".len()..];
            let rest = &rest[rest
                .iter()
                .position(|byte| !byte.is_ascii_whitespace())
                .unwrap_or(rest.len())..];
            rest.strip_prefix(b"/Page").is_some_and(|after| {
                after
                    .first()
                    .is_none_or(|byte| !byte.is_ascii_alphanumeric())
            })
        })
        .count();
    (pages > 0).then_some(pages)
}
