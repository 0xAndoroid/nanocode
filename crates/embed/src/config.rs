use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CyberAccessProgram {
    Standard,
    DaybreakBlue,
    DaybreakRed,
}

impl CyberAccessProgram {
    pub const ALL: [Self; 3] = [Self::Standard, Self::DaybreakBlue, Self::DaybreakRed];

    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "standard" => Ok(Self::Standard),
            "daybreak_blue" | "daybreak-blue" | "daybreakblue" => Ok(Self::DaybreakBlue),
            "daybreak_red" | "daybreak-red" | "daybreakred" => Ok(Self::DaybreakRed),
            other => Err(format!(
                "unknown cyber_access_program {other:?}; expected standard, daybreak_blue, or daybreak_red"
            )),
        }
    }
}

impl From<CyberAccessProgram> for nanocode::codex::CyberAccessProgram {
    fn from(program: CyberAccessProgram) -> Self {
        match program {
            CyberAccessProgram::Standard => Self::Standard,
            CyberAccessProgram::DaybreakBlue => Self::DaybreakBlue,
            CyberAccessProgram::DaybreakRed => Self::DaybreakRed,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GatewayKind {
    Openrouter,
    Vercel,
    Cloudflare,
    CloudflareGateway,
}

impl GatewayKind {
    pub const ALL: [Self; 4] = [
        Self::Openrouter,
        Self::Vercel,
        Self::Cloudflare,
        Self::CloudflareGateway,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Openrouter => "openrouter",
            Self::Vercel => "vercel",
            Self::Cloudflare => "cloudflare",
            Self::CloudflareGateway => "cloudflare-gateway",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GatewayOptions {
    pub gateway: Option<GatewayKind>,
    pub cloudflare_account: Option<String>,
    pub cloudflare_gateway: Option<String>,
    pub gateway_base_url: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GoogleAuth {
    Auto,
    Antigravity,
    GoogleAiPlan,
    ApiKey,
    Vertex,
    VertexExpress,
    Gateway,
}

impl GoogleAuth {
    pub const ALL: [Self; 7] = [
        Self::Auto,
        Self::Antigravity,
        Self::GoogleAiPlan,
        Self::ApiKey,
        Self::Vertex,
        Self::VertexExpress,
        Self::Gateway,
    ];

    pub const fn method(self) -> Option<nanocode::antigravity::AuthMethod> {
        use nanocode::antigravity::AuthMethod;
        match self {
            Self::Auto => None,
            Self::Antigravity => Some(AuthMethod::Antigravity),
            Self::GoogleAiPlan => Some(AuthMethod::GoogleAiPlan),
            Self::ApiKey => Some(AuthMethod::ApiKey),
            Self::Vertex => Some(AuthMethod::Vertex),
            Self::VertexExpress => Some(AuthMethod::VertexExpress),
            Self::Gateway => Some(AuthMethod::Gateway),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GoogleOptions {
    pub auth: Option<GoogleAuth>,
    pub project: Option<String>,
    pub location: Option<String>,
}

impl GoogleOptions {
    pub fn or(self, root: Self) -> Self {
        Self {
            auth: self.auth.or(root.auth),
            project: self.project.or(root.project),
            location: self.location.or(root.location),
        }
    }

    pub async fn resolved_config(
        &self,
        home: &Path,
    ) -> Result<nanocode::antigravity::GoogleConfig, String> {
        let mut config = self.config();
        let lookup = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        };
        if config.method.is_some()
            || config.project.is_some()
            || config.location.is_some()
            || [
                "AGY_LLM_GATEWAY_URL",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
                "GOOGLE_CLOUD_PROJECT",
                "GOOGLE_CLOUD_LOCATION",
                "GOOGLE_APPLICATION_CREDENTIALS",
                "GOOGLE_OAUTH_ACCESS_TOKEN",
            ]
            .iter()
            .any(|name| lookup(name).is_some())
            || lookup("GOOGLE_GENAI_USE_VERTEXAI").is_some_and(|value| {
                matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            })
        {
            return Ok(config);
        }
        let plan = home.join(nanocode::antigravity::PLAN_STATE_FILE);
        match nanocode_platform::spawn_blocking(move || std::fs::symlink_metadata(plan))
            .await
            .map_err(|error| format!("could not check the saved Google AI plan sign-in: {error}"))?
        {
            Ok(_) => {
                config.method = Some(nanocode::antigravity::AuthMethod::GoogleAiPlan);
                return Ok(config);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "could not check the saved Google AI plan sign-in: {error}"
                ));
            }
        }
        let path = home.join(nanocode::antigravity::SUBSCRIPTION_STATE_FILE);
        match nanocode_platform::spawn_blocking(move || std::fs::symlink_metadata(path))
            .await
            .map_err(|error| format!("could not check saved Antigravity subscription: {error}"))?
        {
            Ok(_) => config.method = Some(nanocode::antigravity::AuthMethod::Antigravity),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "could not check saved Antigravity subscription: {error}"
                ));
            }
        }
        Ok(config)
    }

    pub fn config(&self) -> nanocode::antigravity::GoogleConfig {
        nanocode::antigravity::GoogleConfig {
            method: self.auth.and_then(GoogleAuth::method),
            project: self.project.clone(),
            location: self.location.clone(),
            state: None,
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RunnerMode {
    #[default]
    Alongside,
    Replace,
}

impl RunnerMode {
    pub const ALL: [Self; 2] = [Self::Alongside, Self::Replace];
}

#[derive(Clone, Debug, Default)]
pub struct RemoteOptions {
    pub runner_connect: Option<String>,
    pub runner_host: Option<SocketAddr>,
    pub runner_token: Option<String>,
    pub runner_name: Option<String>,
    pub runner_workspace: Option<PathBuf>,
    pub runner_mode: Option<RunnerMode>,
    pub runner_call_timeout_ms: Option<u64>,
    pub runner_connect_timeout_ms: Option<u64>,
    pub tab: bool,
}

impl RemoteOptions {
    pub fn replaces_workspace(&self) -> bool {
        self.tab || self.runner_mode == Some(RunnerMode::Replace)
    }
}
