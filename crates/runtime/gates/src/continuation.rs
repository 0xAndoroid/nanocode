const CONTINUATION: &str = "nanocode:continuation:";

pub fn continuation_id(id: &str) -> Option<&str> {
    id.strip_prefix(CONTINUATION)
}
