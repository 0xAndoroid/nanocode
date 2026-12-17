use std::{collections::HashSet, future::Future, time::Duration};

const MAX_MCP_CATALOG_PAGES: usize = 100;
const MAX_MCP_CATALOG_ITEMS: usize = 2_048;
const MAX_MCP_PAGINATION_CURSOR_BYTES: usize = 64 * 1024;
pub(super) const DEFAULT_MCP_PAGINATION_TIMEOUT: Duration = Duration::from_secs(30);

pub(super) enum CatalogPass {
    Initial,
    Restart,
}

impl CatalogPass {
    pub(super) const fn restart(&mut self) -> Result<(), &'static str> {
        match self {
            Self::Initial => {
                *self = Self::Restart;
                Ok(())
            }
            Self::Restart => Err("unstable tool catalog: tools/list changed again after a restart"),
        }
    }
}

pub(super) async fn collect_paginated<T, R, E, F, Fut>(
    method: &str,
    timeout: Duration,
    current: impl Fn() -> R,
    mut fetch: F,
) -> Result<(R, Vec<T>), E>
where
    R: PartialEq,
    E: From<String>,
    F: FnMut(Option<String>) -> Fut,
    Fut: Future<Output = Result<(Vec<T>, Option<String>), E>>,
{
    let collect = async {
        let mut pass = CatalogPass::Initial;
        'listing: loop {
            let revision = current();
            let mut collected = Vec::new();
            let mut cursor: Option<String> = None;
            let mut seen_cursors = HashSet::new();

            for _ in 0..MAX_MCP_CATALOG_PAGES {
                if cursor.is_some() && current() != revision {
                    pass.restart().map_err(str::to_owned)?;
                    continue 'listing;
                }
                let page = fetch(cursor).await;
                if current() != revision {
                    pass.restart().map_err(str::to_owned)?;
                    continue 'listing;
                }
                let (items, next_cursor) = page?;
                if items.len() > MAX_MCP_CATALOG_ITEMS.saturating_sub(collected.len()) {
                    return Err(format!(
                        "{method} exceeded the catalog limit of {MAX_MCP_CATALOG_ITEMS} items"
                    )
                    .into());
                }
                collected.extend(items);

                let Some(next_cursor) = next_cursor else {
                    return Ok((revision, collected));
                };
                if next_cursor.len() > MAX_MCP_PAGINATION_CURSOR_BYTES {
                    return Err(format!(
                        "{method} returned a pagination cursor exceeding {MAX_MCP_PAGINATION_CURSOR_BYTES} bytes"
                    ).into());
                }
                if !seen_cursors.insert(next_cursor.clone()) {
                    return Err(format!("{method} returned a repeated pagination cursor").into());
                }
                cursor = Some(next_cursor);
            }

            return Err(format!(
                "{method} exceeded the pagination limit of {MAX_MCP_CATALOG_PAGES} pages"
            )
            .into());
        }
    };

    nanocode_platform::timeout(timeout, collect)
        .await
        .map_err(|_| format!("{method} pagination timed out after {timeout:?}"))?
}
