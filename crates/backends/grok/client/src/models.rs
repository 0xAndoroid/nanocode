use nanocode_types_core::Thinking;

pub const DEFAULT_MODEL: &str = "grok-5-beta";
pub const DEFAULT_BASE_URL: &str = "https://api.grok.com/v1";
pub const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 128_000;
pub const DEFAULT_COMPACT_THRESHOLD_PERCENT: u8 = 85;
pub const PINNED_COMPACT_THRESHOLD_PERCENT: u8 = 80;
pub const GROK_5_CONTEXT_WINDOW_TOKENS: u64 = 576_000;
pub const GROK_4_CONTEXT_WINDOW_TOKENS: u64 = 500_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrokModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub system_prompt_label: &'static str,
    pub context_window: u64,
    pub max_output_tokens: u32,
    pub default_thinking: Thinking,
    pub auto_compact_threshold_percent: u8,
    pub supports_backend_search: bool,
    pub supports_code_execution: bool,
}

pub const GROK_5_BETA: GrokModelSpec = GrokModelSpec {
    id: "grok-5-beta",
    display_name: "Grok 5 Beta",
    system_prompt_label: "Grok 5",
    context_window: GROK_5_CONTEXT_WINDOW_TOKENS,
    max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
    default_thinking: Thinking::Medium,
    auto_compact_threshold_percent: PINNED_COMPACT_THRESHOLD_PERCENT,
    supports_backend_search: true,
    supports_code_execution: true,
};

pub const GROK_4_7: GrokModelSpec = GrokModelSpec {
    id: "grok-4.7",
    display_name: "Grok 4.7",
    system_prompt_label: "Grok 4.7",
    context_window: GROK_4_CONTEXT_WINDOW_TOKENS,
    max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
    default_thinking: Thinking::High,
    auto_compact_threshold_percent: PINNED_COMPACT_THRESHOLD_PERCENT,
    supports_backend_search: true,
    supports_code_execution: true,
};

pub const GROK_4_6: GrokModelSpec = GrokModelSpec {
    id: "grok-4.6",
    display_name: "Grok 4.6",
    system_prompt_label: "Grok 4.6",
    context_window: GROK_4_CONTEXT_WINDOW_TOKENS,
    max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
    default_thinking: Thinking::High,
    auto_compact_threshold_percent: PINNED_COMPACT_THRESHOLD_PERCENT,
    supports_backend_search: true,
    supports_code_execution: false,
};

pub const GROK_4_5: GrokModelSpec = GrokModelSpec {
    id: "grok-4.5",
    display_name: "Grok 4.5",
    system_prompt_label: "Grok 4.5",
    context_window: GROK_4_CONTEXT_WINDOW_TOKENS,
    max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
    default_thinking: Thinking::High,
    auto_compact_threshold_percent: PINNED_COMPACT_THRESHOLD_PERCENT,
    supports_backend_search: false,
    supports_code_execution: false,
};

pub const KNOWN_MODELS: [GrokModelSpec; 4] = [GROK_5_BETA, GROK_4_7, GROK_4_6, GROK_4_5];

#[must_use]
pub fn normalize_model_id(raw: &str) -> String {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let bare = lower
        .strip_prefix("xai/")
        .or_else(|| lower.strip_prefix("x-ai/"))
        .or_else(|| lower.strip_prefix("xai:"))
        .unwrap_or(lower.as_str());
    match bare {
        "grok-5" | "grok5" | "grok-5-beta" => GROK_5_BETA.id.to_owned(),
        "grok-4.7" => GROK_4_7.id.to_owned(),
        "grok-4.6" => GROK_4_6.id.to_owned(),
        "grok-4.5" => GROK_4_5.id.to_owned(),
        _ => trimmed.to_owned(),
    }
}

#[must_use]
pub fn model_spec(model: &str) -> GrokModelSpec {
    let normalized = normalize_model_id(model);
    let lower = normalized.to_ascii_lowercase();
    let bare = lower.rsplit('/').next().unwrap_or(lower.as_str());
    if bare == "grok-5-beta" || bare.starts_with("grok-5") {
        return GROK_5_BETA;
    }
    if bare.starts_with("grok-4.7") {
        return GROK_4_7;
    }
    if bare.starts_with("grok-4.6") {
        return GROK_4_6;
    }
    if bare.starts_with("grok-4.5") {
        return GROK_4_5;
    }
    GrokModelSpec {
        id: DEFAULT_MODEL,
        display_name: "Grok",
        system_prompt_label: "Grok",
        context_window: GROK_4_CONTEXT_WINDOW_TOKENS,
        max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
        default_thinking: Thinking::Medium,
        auto_compact_threshold_percent: DEFAULT_COMPACT_THRESHOLD_PERCENT,
        supports_backend_search: true,
        supports_code_execution: false,
    }
}

#[must_use]
pub fn default_context_window(model: &str) -> u64 {
    model_spec(model).context_window
}

#[must_use]
pub fn default_max_output_tokens(model: &str) -> u32 {
    model_spec(model).max_output_tokens
}

#[must_use]
pub fn default_auto_compact_threshold_percent(model: &str) -> u8 {
    model_spec(model).auto_compact_threshold_percent
}

#[must_use]
pub fn reasoning_effort_wire(model: &str, thinking: Thinking) -> Option<&'static str> {
    let normalized = normalize_model_id(model);
    let lower = normalized.to_ascii_lowercase();
    let bare = lower.rsplit('/').next().unwrap_or(lower.as_str());
    let is_grok5 = bare.starts_with("grok-5");
    let is_grok45 = bare.starts_with("grok-4.5");
    match thinking {
        Thinking::None => None,
        Thinking::Low => Some("low"),
        Thinking::Medium => Some("medium"),
        Thinking::High => Some("high"),
        Thinking::Xhigh | Thinking::Max | Thinking::Ultra => {
            if is_grok5 {
                Some("max")
            } else if is_grok45 {
                Some("high")
            } else {
                Some("xhigh")
            }
        }
        Thinking::Persistent => Some(if is_grok5 { "max" } else { "high" }),
    }
}
