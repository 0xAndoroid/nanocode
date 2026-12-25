#![cfg(not(target_family = "wasm"))]

pub mod auth_mode;
pub mod config;
pub mod continuation;
pub mod embedded;
pub mod host;
pub mod identity;
pub mod login;
pub mod models;
pub mod quota;
#[doc(hidden)]
pub mod sim;

pub mod tools {
    pub use nanocode_tool_contracts::*;
    pub use nanocode_tool_provider::{
        DescriptionFuture, DynamicToolProvider, SessionEnvironment, ToolExposure,
    };
    pub use nanocode_types_core::ImageDetail;
}

pub use host::{apply_tier, read_committed_host_binding};
pub use nanocode::backend::{CompactionResult, CompactionStatus, StagedToolDescription};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeWebSupport {
    pub search: Result<(), String>,
    pub fetch: Result<(), String>,
}

#[must_use]
pub fn native_web_support(
    harness: config::Harness,
    model: &str,
    provider: Option<&str>,
    base_url: Option<&str>,
) -> NativeWebSupport {
    use config::Harness;
    match harness {
        Harness::Claude => NativeWebSupport {
            search: Ok(()),
            fetch: Ok(()),
        },
        Harness::Antigravity => NativeWebSupport {
            search: Ok(()),
            fetch: Err("Antigravity has no native web fetch tool".into()),
        },
        Harness::Pi => NativeWebSupport {
            search: Err("pi has no native web search tool".into()),
            fetch: Err("pi has no native web fetch tool".into()),
        },
        Harness::Codex => {
            let gateway = provider.is_some_and(|name| Harness::named(name) != Some(Harness::Codex))
                || base_url.is_some_and(|url| {
                    url.trim_end_matches('/') != auth_mode::OPENAI_FIRST_PARTY_BASE_URL
                });
            use nanocode::codex_tools::{NativeWebRoute, native_web_route};
            match model.trim().parse::<nanocode::Model>().and_then(|model| native_web_route(model, gateway).map_err(String::from)) {
                Ok(NativeWebRoute::Standalone) => NativeWebSupport { search: Ok(()), fetch: Ok(()) },
                Ok(NativeWebRoute::Responses) => NativeWebSupport {
                    search: Ok(()),
                    fetch: Err("Codex has no standalone native web_fetch on this route; with default search, OpenAI Responses web_search opens URLs server-side".into()),
                },
                Err(reason) => NativeWebSupport { search: Err(reason.clone()), fetch: Err(reason) },
            }
        }
    }
}
