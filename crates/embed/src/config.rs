#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Harness {
    Codex,
    Claude,
    Antigravity,
    Pi,
}

impl Harness {
    pub const ALL: [Self; 4] = [Self::Codex, Self::Claude, Self::Antigravity, Self::Pi];

    pub fn named(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "codex" | "openai" | "chatgpt" => Some(Self::Codex),
            "claude" | "anthropic" => Some(Self::Claude),
            "antigravity" | "google" | "gemini" => Some(Self::Antigravity),
            "pi" => Some(Self::Pi),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Antigravity => "antigravity",
            Self::Pi => "pi",
        }
    }

    pub fn family(self) -> nanocode::HarnessFamily {
        match self {
            Self::Codex => nanocode::HarnessFamily::Codex,
            Self::Claude => nanocode::HarnessFamily::Claude,
            Self::Antigravity => nanocode::HarnessFamily::new(nanocode::antigravity::FAMILY),
            Self::Pi => nanocode::HarnessFamily::new(nanocode::pi::FAMILY),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AuthMode {
    #[default]
    Auto,
    Plan,
    ApiKey,
}

impl AuthMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Plan, Self::ApiKey];
}
