use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageWindow {
    images: Option<usize>,
    bytes: ByteBudget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ByteBudget {
    Unlimited,
    Request(usize),
    History(usize),
}

impl ImageWindow {
    pub const CLAUDE_MAX_BYTES: usize = 20 * 1024 * 1024;
    const CLAUDE_API_REQUEST_BYTES: usize = 128_000_000;
    const CLAUDE_API_OTHER_CONTENT_BYTES: usize = 32_000_000;
    pub const CLAUDE: Self = Self::limited(Some(100), ByteBudget::Request(Self::CLAUDE_MAX_BYTES));
    pub const CLAUDE_LONG_CONTEXT: Self =
        Self::limited(Some(600), ByteBudget::Request(Self::CLAUDE_MAX_BYTES));
    pub const CODEX: Self = Self::limited(Some(500), ByteBudget::History(20 * 1024 * 1024));
    pub const WORKERS_AI: Self = Self::limited(Some(8), ByteBudget::Unlimited);
    pub const GATEWAY: Self = Self::limited(None, ByteBudget::Request(2_641_785));
    pub const WORKERS_AI_GATEWAY: Self = Self::limited(Some(8), ByteBudget::Request(2_641_785));
    const IMAGES_PER_BUDGET: usize = 8;

    const fn limited(images: Option<usize>, bytes: ByteBudget) -> Self {
        Self { images, bytes }
    }

    #[must_use]
    pub const fn on_claude_api(self) -> Self {
        Self {
            bytes: ByteBudget::Request(
                Self::CLAUDE_API_REQUEST_BYTES - Self::CLAUDE_API_OTHER_CONTENT_BYTES,
            ),
            ..self
        }
    }

    #[must_use]
    pub const fn image_bytes(self) -> Option<usize> {
        match self.bytes {
            ByteBudget::Request(bytes) => Some(bytes / Self::IMAGES_PER_BUDGET),
            ByteBudget::Unlimited | ByteBudget::History(_) => None,
        }
    }

    #[must_use]
    pub fn bound(self, data: &str) -> Option<Result<(String, &'static str), &'static str>> {
        let budget = self.image_bytes()?;
        (data.len() > budget).then(|| crate::bound_base64(data, budget))
    }

    #[must_use]
    pub fn evicted(self, images: usize) -> usize {
        let Some(limit) = self.images.filter(|limit| images > *limit) else {
            return 0;
        };
        let batch = limit.div_ceil(2).max(1);
        ((images - limit).div_ceil(batch) * batch).min(images)
    }

    #[must_use]
    pub fn evicted_sizes(self, sizes: &[usize]) -> usize {
        self.evictions(sizes, std::iter::repeat_n(1, sizes.len()))
            .evicted()
    }

    #[must_use]
    pub fn evictions(self, sizes: &[usize], rounds: impl IntoIterator<Item = usize>) -> Evictions {
        let mut replay = Replay::default();
        let mut end = 0;
        for round in rounds {
            let start = end;
            end += round;
            replay.bytes += sizes[start..end].iter().sum::<usize>();
            let over_budget = match self.bytes {
                ByteBudget::Request(bytes) | ByteBudget::History(bytes) => {
                    (replay.bytes > bytes).then_some(bytes)
                }
                ByteBudget::Unlimited => None,
            };
            if let Some(images) = self.images {
                let scheduled = self.evicted(end).min(start);
                replay.evict_while(sizes, Limit::Images(images), None, |evicted, _| {
                    evicted < scheduled
                });
            }
            if let Some(budget) = over_budget {
                replay.evict_while(sizes, Limit::Bytes(budget), None, |evicted, bytes| {
                    evicted < start && bytes > budget / 2
                });
            }
            let arrived = Some(start..end);
            if let Some(images) = self.images {
                replay.evict_while(
                    sizes,
                    Limit::Images(images),
                    arrived.clone(),
                    |evicted, _| end - evicted > images,
                );
            }
            if let ByteBudget::Request(budget) = self.bytes
                && replay.bytes > budget
            {
                replay.evict_while(sizes, Limit::Bytes(budget), arrived, |_, bytes| {
                    bytes > budget
                });
            }
        }
        Evictions(replay.evictions)
    }
}

#[derive(Clone, Copy, Debug)]
enum Limit {
    Images(usize),
    Bytes(usize),
}

impl std::fmt::Display for Limit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Images(images) => write!(formatter, "limit of {images} images"),
            Self::Bytes(bytes) => write!(
                formatter,
                "limit of {:.1} MiB of image data",
                *bytes as f64 / f64::from(1 << 20)
            ),
        }
    }
}

#[derive(Debug)]
struct Eviction {
    images: Range<usize>,
    limit: Limit,
    unseen_of: Option<Range<usize>>,
}

#[derive(Default)]
struct Replay {
    evicted: usize,
    bytes: usize,
    evictions: Vec<Eviction>,
}

impl Replay {
    fn evict_while(
        &mut self,
        sizes: &[usize],
        limit: Limit,
        unseen_of: Option<Range<usize>>,
        over: impl Fn(usize, usize) -> bool,
    ) {
        let start = self.evicted;
        while over(self.evicted, self.bytes) {
            self.bytes -= sizes[self.evicted];
            self.evicted += 1;
        }
        if start < self.evicted {
            self.evictions.push(Eviction {
                images: start..self.evicted,
                limit,
                unseen_of,
            });
        }
    }
}

#[derive(Debug, Default)]
pub struct Evictions(Vec<Eviction>);

impl Evictions {
    #[must_use]
    pub fn evicted(&self) -> usize {
        self.0.last().map_or(0, |eviction| eviction.images.end)
    }

    #[must_use]
    pub fn omitted(&self, image: usize, reference: &str) -> Option<String> {
        let Eviction {
            images,
            limit,
            unseen_of,
        } = self
            .0
            .iter()
            .find(|eviction| eviction.images.contains(&image))?;
        let reference = reference
            .strip_prefix("data:")
            .and_then(|data| data.split([';', ',']).next())
            .map_or_else(|| reference.to_owned(), |media| format!("inline {media}"));
        Some(match unseen_of {
            None => format!(
                "[image omitted from this request by the {limit}; older images dropped together at this point: {}: {reference}]",
                images.len()
            ),
            Some(arrived) => format!(
                "[image omitted from this request before you could see it: image {} of {} that arrived together, of which images {} to {} exceeded the {limit}; read only those again, in smaller batches: {reference}]",
                image - arrived.start + 1,
                arrived.len(),
                images.start - arrived.start + 1,
                images.end - arrived.start,
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ImageWindow;

    #[test]
    fn codex_image_window_batches_seen_frames_without_bounding_new_ones() {
        let window = ImageWindow::CODEX;
        assert_eq!(window.image_bytes(), None);
        let sizes = [1024 * 1024; 30];
        let evictions = window.evictions(&sizes, [10, 10, 1, 9]);
        assert_eq!(evictions.evicted(), 11);
        assert!(
            evictions
                .omitted(10, "blob")
                .unwrap()
                .contains("older images dropped together at this point: 11")
        );
        assert_eq!(window.evictions(&sizes, [5, 25]).evicted(), 5);
    }

    #[test]
    fn claude_windows_do_not_evict_at_or_below_byte_ceiling() {
        let sizes = vec![1024 * 1024; 20];
        assert_eq!(sizes.iter().sum::<usize>(), ImageWindow::CLAUDE_MAX_BYTES);
        assert_eq!(ImageWindow::CLAUDE.evicted_sizes(&sizes), 0);
        assert_eq!(ImageWindow::CLAUDE_LONG_CONTEXT.evicted_sizes(&sizes), 0);
    }

    #[test]
    fn claude_windows_evict_in_half_budget_batches_for_cache_stability() {
        let one_mib = 1024 * 1024;
        let sizes_21 = vec![one_mib; 21];
        assert_eq!(ImageWindow::CLAUDE.evicted_sizes(&sizes_21), 11);
        assert_eq!(ImageWindow::CLAUDE_LONG_CONTEXT.evicted_sizes(&sizes_21), 11);

        for count in 22..=31 {
            let sizes = vec![one_mib; count];
            assert_eq!(
                ImageWindow::CLAUDE.evicted_sizes(&sizes),
                11,
                "expected stable eviction count for {count} images"
            );
        }

        let sizes_32 = vec![one_mib; 32];
        assert_eq!(ImageWindow::CLAUDE.evicted_sizes(&sizes_32), 22);
    }

    #[test]
    fn images_the_model_has_not_seen_are_only_omitted_past_the_request_limit() {
        let ten_mb = 10_000_000;
        let window = ImageWindow::CLAUDE_LONG_CONTEXT.on_claude_api();

        assert_eq!(window.evictions(&[ten_mb; 9], [2, 7]).evicted(), 0);

        let seen_then_unseen = window.evictions(&[ten_mb; 11], [2, 9]);
        assert_eq!(seen_then_unseen.evicted(), 2);
        assert_eq!(
            seen_then_unseen
                .omitted(1, "data:image/png;base64,AAAA")
                .unwrap(),
            "[image omitted from this request by the limit of 91.6 MiB of image data; older images dropped together at this point: 2: inline image/png]"
        );

        let oversized = window.evictions(&[ten_mb; 14], [2, 12]);
        assert_eq!(oversized.evicted(), 5);
        assert_eq!(
            oversized.omitted(3, "data:image/png;base64,AAAA").unwrap(),
            "[image omitted from this request before you could see it: image 2 of 12 that arrived together, of which images 1 to 3 exceeded the limit of 91.6 MiB of image data; read only those again, in smaller batches: inline image/png]"
        );
        assert_eq!(oversized.omitted(5, "data:image/png;base64,AAAA"), None);

        let too_many = ImageWindow::WORKERS_AI.evictions(&[0; 14], [4, 10]);
        assert_eq!(too_many.evicted(), 6);
        assert!(
            too_many
                .omitted(3, "blob")
                .unwrap()
                .contains("limit of 8 images; older")
        );
        assert!(
            too_many
                .omitted(5, "blob")
                .unwrap()
                .contains("images 1 to 2 exceeded the limit of 8 images")
        );
    }
}
