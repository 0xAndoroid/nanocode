use nanocode_backend_antigravity::formats;

use super::{Family, gatelog, timed};
use crate::antigravitydurable::prepared;

pub(super) const FAMILY: Family = Family {
    name: formats::TAIL_FAMILY,
    versions,
    write,
    read,
};

fn versions() -> Vec<String> {
    formats::tail_releases()
        .into_iter()
        .map(|(format, _)| format.to_string())
        .collect()
}

fn write(_version: &str) -> Result<Vec<u8>, String> {
    gatelog::frozen(|gates| {
        timed("golden antigravity tail", async |clock| {
            prepared::golden_tail(gates, clock).await
        })
    })
}

fn read(_version: &str, bytes: &[u8]) -> Result<String, String> {
    let gates = gatelog::thawed(bytes)?;
    timed("golden antigravity tail read", async |clock| {
        prepared::golden_reading(gates, clock).await
    })
}
