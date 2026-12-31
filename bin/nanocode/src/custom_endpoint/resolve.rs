use nanocode::codex::transport::ApiFormat;

pub(crate) const API_FORMAT: &str = "NANOCODE_API_FORMAT";
pub(crate) const OPENAI_BASE_URLS: [&str; 2] = ["NANOCODE_OPENAI_BASE_URL", "OPENAI_BASE_URL"];
pub(crate) const ANTHROPIC_BASE_URLS: [&str; 2] =
    ["NANOCODE_ANTHROPIC_BASE_URL", "ANTHROPIC_BASE_URL"];
pub(crate) const OPENAI_CREDENTIALS: [&str; 2] = ["NANOCODE_OPENAI_API_KEY", "OPENAI_API_KEY"];
pub(crate) const ANTHROPIC_CREDENTIALS: [(&str, AnthropicScheme); 4] = [
    ("NANOCODE_ANTHROPIC_API_KEY", AnthropicScheme::ApiKey),
    ("NANOCODE_ANTHROPIC_AUTH_TOKEN", AnthropicScheme::Bearer),
    ("ANTHROPIC_API_KEY", AnthropicScheme::ApiKey),
    ("ANTHROPIC_AUTH_TOKEN", AnthropicScheme::Bearer),
];
pub(crate) const SAVED_OPENAI_API_KEY: &str = "openai-api-key";
pub(crate) const SAVED_OPENAI_BASE_URL: &str = "openai-base-url";

pub(crate) type Environment<'a> = &'a dyn Fn(&str) -> Option<String>;
pub(crate) type Saved<'a> = &'a dyn Fn(&str) -> Result<Option<Credential>, String>;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Flags<'a> {
    pub(crate) base_url: Option<&'a str>,
    pub(crate) api_format: Option<ApiFormat>,
    pub(crate) gateway: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AnthropicScheme {
    ApiKey,
    Bearer,
}

#[derive(Clone, Eq, PartialEq)]
pub(crate) struct Credential {
    pub(crate) source: String,
    pub(crate) secret: String,
}

impl std::fmt::Debug for Credential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Credential")
            .field("source", &self.source)
            .field("secret", &"[redacted]")
            .finish()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct OpenAiEndpoint {
    pub(crate) format: ApiFormat,
    pub(crate) url: String,
    pub(crate) key: Option<Credential>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct AnthropicEndpoint {
    pub(crate) url: String,
    pub(crate) credential: Option<(AnthropicScheme, Credential)>,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum SessionEndpoint {
    OpenAi(OpenAiEndpoint),
    Anthropic(AnthropicEndpoint),
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum OpenAi {
    Unset(Option<Credential>),
    Official { key: Credential, remember: bool },
    Custom(OpenAiEndpoint),
}

fn environment_format(environment: Environment<'_>) -> Result<Option<ApiFormat>, String> {
    environment(API_FORMAT)
        .map(|value| {
            value
                .parse()
                .map_err(|error| format!("{API_FORMAT}: {error}"))
        })
        .transpose()
}

pub(crate) fn requested_format(
    flags: &Flags<'_>,
    environment: Environment<'_>,
) -> Result<Option<ApiFormat>, String> {
    match flags.api_format {
        Some(format) => Ok(Some(format)),
        None => environment_format(environment),
    }
}

fn endpoint(format: ApiFormat, source: &str, url: &str) -> Result<String, String> {
    format
        .endpoint(url)
        .map_err(|error| format!("{source}: {error}"))
}

fn first(names: &[&str], environment: Environment<'_>) -> Option<Credential> {
    names.iter().find_map(|name| {
        environment(name).map(|secret| Credential {
            source: (*name).to_owned(),
            secret,
        })
    })
}

fn anthropic_credential(environment: Environment<'_>) -> Option<(AnthropicScheme, Credential)> {
    ANTHROPIC_CREDENTIALS
        .iter()
        .find_map(|(name, scheme)| Some((*scheme, first(&[*name], environment)?)))
}

pub(crate) fn session(
    flags: &Flags<'_>,
    environment: Environment<'_>,
) -> Result<Option<SessionEndpoint>, String> {
    let Some(url) = flags.base_url else {
        return Ok(None);
    };
    if flags.gateway {
        return Err(
            "--base-url cannot be combined with --gateway or --gateway-base-url".to_owned(),
        );
    }
    let format = requested_format(flags, environment)?.ok_or_else(|| {
        format!(
            "--base-url needs --api-format openai-chat, openai-responses or anthropic (or {API_FORMAT})"
        )
    })?;
    let url = endpoint(format, "--base-url", url)?;
    Ok(Some(match format {
        ApiFormat::OpenAiChat | ApiFormat::OpenAiResponses => {
            SessionEndpoint::OpenAi(OpenAiEndpoint {
                format,
                url,
                key: first(&OPENAI_CREDENTIALS, environment),
            })
        }
        ApiFormat::Anthropic => SessionEndpoint::Anthropic(AnthropicEndpoint {
            url,
            credential: anthropic_credential(environment),
        }),
    }))
}

pub(crate) fn anthropic(environment: Environment<'_>) -> Result<Option<AnthropicEndpoint>, String> {
    let Some(base) = first(&ANTHROPIC_BASE_URLS, environment) else {
        return Ok(None);
    };
    Ok(Some(AnthropicEndpoint {
        url: endpoint(ApiFormat::Anthropic, &base.source, &base.secret)?,
        credential: anthropic_credential(environment),
    }))
}

pub(crate) fn openai(
    flags: &Flags<'_>,
    environment: Environment<'_>,
    saved: Saved<'_>,
) -> Result<OpenAi, String> {
    if flags.api_format == Some(ApiFormat::Anthropic)
        && first(&ANTHROPIC_BASE_URLS, environment).is_none()
    {
        return Err(format!(
            "--api-format anthropic needs --base-url, {} or {}",
            ANTHROPIC_BASE_URLS[0], ANTHROPIC_BASE_URLS[1]
        ));
    }
    let key = first(&OPENAI_CREDENTIALS, environment);
    let names = if flags.gateway {
        &OPENAI_BASE_URLS[..1]
    } else {
        &OPENAI_BASE_URLS[..]
    };
    let remember = key.is_some();
    let (base, key) = match (first(names, environment), key) {
        (Some(base), key) => (Some(base), key),
        (None, Some(key)) => (None, Some(key)),
        (None, None) if flags.gateway => (None, None),
        (None, None) => match saved(SAVED_OPENAI_API_KEY)? {
            Some(key) => (saved(SAVED_OPENAI_BASE_URL)?, Some(key)),
            None => (None, None),
        },
    };
    let Some(base) = base else {
        if let Some(format @ (ApiFormat::OpenAiChat | ApiFormat::OpenAiResponses)) =
            flags.api_format
        {
            return Err(format!(
                "--api-format {format} needs --base-url, {} or {}",
                OPENAI_BASE_URLS[0], OPENAI_BASE_URLS[1]
            ));
        }
        return Ok(match key {
            Some(key) if !flags.gateway => OpenAi::Official { key, remember },
            key => OpenAi::Unset(key),
        });
    };
    let format = match requested_format(flags, environment)? {
        Some(ApiFormat::OpenAiChat) => ApiFormat::OpenAiChat,
        Some(ApiFormat::OpenAiResponses | ApiFormat::Anthropic) | None => {
            ApiFormat::OpenAiResponses
        }
    };
    Ok(OpenAi::Custom(OpenAiEndpoint {
        format,
        url: endpoint(format, &base.source, &base.secret)?,
        key,
    }))
}
