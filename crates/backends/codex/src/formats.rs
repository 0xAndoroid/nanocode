pub const MODEL_CUT_FAMILY: &str = "codex_model_cut";

pub const MODEL_CUT_VERSION: u8 = 1;

const MODEL_CUT_RELEASES: [(u8, Option<&str>); 1] = [(MODEL_CUT_VERSION, None)];

pub const DEFAULT_MODEL_CUT: Option<u8> = None;

#[must_use]
pub fn model_cut_releases() -> Vec<(u8, Option<&'static str>)> {
    MODEL_CUT_RELEASES.to_vec()
}

#[must_use]
pub const fn model_cut_default() -> Option<u8> {
    DEFAULT_MODEL_CUT
}

#[must_use]
pub fn model_cut_written() -> bool {
    model_cut_default().is_some() || crate::sim::model_cut_released()
}
