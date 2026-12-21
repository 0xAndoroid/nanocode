pub(crate) mod host;
#[cfg(not(target_family = "wasm"))]
mod native;

pub(crate) use host::HostViewPdfHandler;
#[cfg(not(target_family = "wasm"))]
pub(crate) use native::ViewPdfHandler;
