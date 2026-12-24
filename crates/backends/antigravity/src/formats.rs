pub const TAIL_FAMILY: &str = "antigravity_tail";

pub const TAIL_VERSION: u8 = 1;

const TAIL_RELEASES: [(u8, Option<&str>); 1] = [(TAIL_VERSION, None)];

#[must_use]
pub fn tail_releases() -> Vec<(u8, Option<&'static str>)> {
    TAIL_RELEASES.to_vec()
}
