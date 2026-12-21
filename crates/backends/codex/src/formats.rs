pub const INPUT_FILE_FAMILY: &str = "codex_input_file";

pub const INPUT_FILE_VERSION: u8 = 1;

const INPUT_FILE_RELEASES: [(u8, Option<&str>); 1] = [(INPUT_FILE_VERSION, None)];

pub const DEFAULT_INPUT_FILE: Option<u8> = None;

#[must_use]
pub fn input_file_releases() -> Vec<(u8, Option<&'static str>)> {
    INPUT_FILE_RELEASES.to_vec()
}

#[must_use]
pub fn input_file_default() -> Option<u8> {
    assert!(
        DEFAULT_INPUT_FILE.is_none_or(|default| INPUT_FILE_RELEASES
            .iter()
            .any(|(format, release)| *format == default && release.is_some())),
        "a release reads the default Codex input file"
    );
    DEFAULT_INPUT_FILE
}

#[must_use]
pub fn input_files_written() -> bool {
    input_file_default().is_some()
        || crate::sim::input_files_released()
        || crate::sim::mutated(crate::sim::Mutation::InputFileUngated)
}
