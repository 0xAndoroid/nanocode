use std::{fmt, str::FromStr};

use nanocode_http::types::Uri;

const API_VERSION: &str = "/v1";
const MODELS: &str = "/models";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ApiFormat {
    OpenAiChat,
    OpenAiResponses,
    Anthropic,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EndpointError {
    NotAbsolute,
    Scheme,
    Credentials,
    Query,
    Fragment,
    FormatMismatch(ApiFormat),
}

impl EndpointError {
    #[must_use]
    pub const fn detail(self) -> &'static str {
        match self {
            Self::NotAbsolute => "the endpoint must be an absolute http or https URL with a host",
            Self::Scheme => "the endpoint must use http or https",
            Self::Credentials => {
                "the endpoint must not embed credentials; set the API key in the environment"
            }
            Self::Query => "the endpoint must not contain a query string",
            Self::Fragment => "the endpoint must not contain a fragment",
            Self::FormatMismatch(ApiFormat::OpenAiChat) => {
                "an openai-chat endpoint must not end with /responses or /messages"
            }
            Self::FormatMismatch(ApiFormat::OpenAiResponses) => {
                "an openai-responses endpoint must not end with /chat/completions or /messages"
            }
            Self::FormatMismatch(ApiFormat::Anthropic) => {
                "an anthropic endpoint must not end with /chat/completions or /responses"
            }
        }
    }
}

impl fmt::Display for EndpointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.detail())
    }
}

impl std::error::Error for EndpointError {}

struct Endpoint<'a> {
    origin: &'a str,
    path: &'a str,
}

impl<'a> Endpoint<'a> {
    fn parse(url: &'a str) -> Result<Self, EndpointError> {
        let url = url.trim();
        if url.contains('#') {
            return Err(EndpointError::Fragment);
        }
        let uri: Uri = url.parse().map_err(|_| EndpointError::NotAbsolute)?;
        let (Some(scheme), Some(authority)) = (uri.scheme_str(), uri.authority()) else {
            return Err(EndpointError::NotAbsolute);
        };
        if authority.as_str().contains('@') {
            return Err(EndpointError::Credentials);
        }
        let host = authority.host();
        if host.is_empty() || (authority.as_str() != host && authority.port_u16().is_none()) {
            return Err(EndpointError::NotAbsolute);
        }
        if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
            return Err(EndpointError::Scheme);
        }
        if uri.query().is_some() {
            return Err(EndpointError::Query);
        }
        let url = url.trim_end_matches('/');
        let path_length = uri.path().trim_end_matches('/').len();
        let (origin, path) = url.split_at(url.len() - path_length);
        Ok(Self { origin, path })
    }
}

impl ApiFormat {
    pub const ALL: [Self; 3] = [Self::OpenAiChat, Self::OpenAiResponses, Self::Anthropic];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiChat => "openai-chat",
            Self::OpenAiResponses => "openai-responses",
            Self::Anthropic => "anthropic",
        }
    }

    const fn leaf(self) -> &'static str {
        match self {
            Self::OpenAiChat => "/chat/completions",
            Self::OpenAiResponses => "/responses",
            Self::Anthropic => "/messages",
        }
    }

    fn version(self, path: &str) -> &'static str {
        let versioned = match self {
            Self::OpenAiChat | Self::OpenAiResponses => !path.is_empty(),
            Self::Anthropic => path.ends_with(API_VERSION),
        };
        if versioned { "" } else { API_VERSION }
    }

    pub fn endpoint(self, url: &str) -> Result<String, EndpointError> {
        let endpoint = Endpoint::parse(url)?;
        match Self::ALL
            .into_iter()
            .find(|format| endpoint.path.ends_with(format.leaf()))
        {
            Some(format) if format == self => Ok(format!("{}{}", endpoint.origin, endpoint.path)),
            Some(_) => Err(EndpointError::FormatMismatch(self)),
            None => Ok(format!(
                "{}{}{}{}",
                endpoint.origin,
                endpoint.path,
                self.version(endpoint.path),
                self.leaf()
            )),
        }
    }

    pub fn api_base_url(self, url: &str) -> Result<String, EndpointError> {
        let mut endpoint = self.endpoint(url)?;
        endpoint.truncate(endpoint.len() - self.leaf().len());
        Ok(endpoint)
    }
}

impl fmt::Display for ApiFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for ApiFormat {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|format| format.as_str() == value)
            .ok_or_else(|| {
                format!(
                    "invalid API format {value:?}; expected openai-chat, openai-responses or anthropic"
                )
            })
    }
}

pub fn models_endpoint(url: &str) -> Result<String, EndpointError> {
    let endpoint = Endpoint::parse(url)?;
    if endpoint.path.ends_with(MODELS) {
        return Ok(format!("{}{}", endpoint.origin, endpoint.path));
    }
    let path = [ApiFormat::OpenAiChat, ApiFormat::OpenAiResponses]
        .into_iter()
        .find_map(|format| endpoint.path.strip_suffix(format.leaf()))
        .unwrap_or(endpoint.path);
    let version = ApiFormat::OpenAiChat.version(path);
    Ok(format!("{}{path}{version}{MODELS}", endpoint.origin))
}

pub(crate) fn is_custom(url: &str) -> bool {
    Endpoint::parse(url).is_ok() && !super::anthropic::is_openai_default_url(url)
}

pub(crate) fn responses_url(api_base_url: &str) -> String {
    let base = api_base_url.trim_end_matches('/');
    let leaf = ApiFormat::OpenAiResponses.leaf();
    if base
        .strip_suffix(leaf)
        .is_some_and(|parent| !parent.ends_with('/'))
    {
        base.to_owned()
    } else {
        format!("{base}{leaf}")
    }
}
