pub(crate) mod resolve;

use std::path::Path;

use nanocode::codex::transport::{ApiFormat, ChatGateway, ResponsesTransport, models_endpoint};
use nanocode_http::types::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};

use crate::{cli::GatewayArgs, host::ModelClients};
use resolve::{
    ANTHROPIC_BASE_URLS, ANTHROPIC_CREDENTIALS, API_FORMAT, AnthropicEndpoint, AnthropicScheme,
    Credential, Flags, OPENAI_BASE_URLS, OPENAI_CREDENTIALS, OpenAi, OpenAiEndpoint,
    SAVED_OPENAI_API_KEY, SAVED_OPENAI_BASE_URL, SessionEndpoint,
};

const MODELS_URL: &str = "NANOCODE_MODELS_URL";
const SAVED_ANTHROPIC_API_KEY: &str = "anthropic-api-key";
const LIST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

fn env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn flags(args: &GatewayArgs) -> Flags<'_> {
    Flags {
        base_url: args.base_url.as_deref(),
        api_format: args.api_format,
        gateway: args.gateway.is_some() || args.gateway_base_url.is_some(),
    }
}

pub(crate) fn may_list_models(clients: &ModelClients, args: &GatewayArgs, home: &Path) -> bool {
    if args.base_url.is_some() {
        return resolve::requested_format(&flags(args), &env) != Ok(Some(ApiFormat::Anthropic));
    }
    env(MODELS_URL).is_some()
        || (!clients.supplies_openai()
            && (args.api_format.is_some()
                || OPENAI_BASE_URLS.into_iter().any(|name| env(name).is_some())
                || !matches!(home.join(SAVED_OPENAI_BASE_URL).try_exists(), Ok(false))))
}

pub(crate) fn subscriptions(
    clients: ModelClients,
    args: &GatewayArgs,
    home: &Path,
) -> Result<ModelClients, String> {
    if !home.is_absolute() || !home.is_dir() {
        return Err("--auth-home must be an existing absolute directory".to_owned());
    }
    if args.base_url.is_some() || args.api_format.is_some() {
        return Err("--auth-home cannot be combined with --base-url or --api-format".to_owned());
    }
    if args.gateway.is_some() || clients.supplies_openai() || clients.supplies_claude() {
        return Err("--auth-home cannot be combined with a gateway or supplied client".to_owned());
    }
    if let Some(name) = [API_FORMAT, MODELS_URL, "CODEX_AUTHAPI_BASE_URL"]
        .into_iter()
        .chain(OPENAI_BASE_URLS)
        .chain(ANTHROPIC_BASE_URLS)
        .chain(OPENAI_CREDENTIALS)
        .chain(ANTHROPIC_CREDENTIALS.map(|(name, _)| name))
        .find(|name| env(name).is_some())
        .or_else(|| crate::vertex_claude::enabled().then_some(crate::vertex_claude::USE_VERTEX))
    {
        return Err(format!(
            "unset {name} to use --auth-home for subscription logins"
        ));
    }
    let directory = home
        .canonicalize()
        .map_err(|error| format!("--auth-home: {error}"))?;
    Ok(clients.subscriptions(directory))
}

pub fn apply(
    clients: ModelClients,
    args: &GatewayArgs,
    home: &Path,
) -> Result<ModelClients, String> {
    let flags = flags(args);
    match resolve::session(&flags, &env)? {
        Some(SessionEndpoint::OpenAi(endpoint)) if !clients.supplies_openai() => {
            custom_openai(clients.for_session_endpoint(), endpoint, None)
        }
        Some(SessionEndpoint::Anthropic(endpoint)) if !clients.supplies_claude() => {
            custom_anthropic(clients.for_session_endpoint(), endpoint)
        }
        Some(_) => {
            Err("this binary supplies its own model client; --base-url is unavailable".to_owned())
        }
        None => {
            let clients = openai(anthropic(clients, home)?, &flags, home)?;
            let clients = crate::opencode_go::apply(clients, home)?;
            crate::openrouter::apply(clients, home)
        }
    }
}

fn openai(clients: ModelClients, flags: &Flags<'_>, home: &Path) -> Result<ModelClients, String> {
    let route = if clients.supplies_openai() {
        OpenAi::Unset(OPENAI_CREDENTIALS.into_iter().find_map(|name| {
            env(name).map(|secret| Credential {
                source: name.to_owned(),
                secret,
            })
        }))
    } else {
        resolve::openai(flags, &env, &|name| {
            let path = home.join(name);
            Ok(saved(&path)?.map(|secret| Credential {
                source: path.display().to_string(),
                secret,
            }))
        })?
    };
    match route {
        OpenAi::Unset(key) => match env(MODELS_URL) {
            Some(url) => listing(clients, url, key),
            None => Ok(clients),
        },
        OpenAi::Official { key, remember } => official_openai(clients, key, remember, home),
        OpenAi::Custom(endpoint) => custom_openai(clients, endpoint, Some(home)),
    }
}

fn official_openai(
    clients: ModelClients,
    key: Credential,
    remembers: bool,
    home: &Path,
) -> Result<ModelClients, String> {
    if remembers {
        check_header(&key)?;
        let path = home.join(SAVED_OPENAI_API_KEY);
        let base_path = home.join(SAVED_OPENAI_BASE_URL);
        if let Err(error) = remember(&path, &key.secret).and_then(|()| forget(&base_path)) {
            eprintln!(
                "nanocode: could not save {} to {}: {error}",
                key.source,
                path.display()
            );
        }
    }
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    let clients = match env(MODELS_URL) {
        Some(url) => listing(clients, url, Some(key.clone()))?,
        None => clients,
    };
    if signed_in_to_chatgpt(home, &key.source)? {
        return Ok(clients);
    }
    let auth = nanocode::codex::OpenAiAuth::api_key(key.secret);
    Ok(clients.openai(move || nanocode::OpenAi::builder(auth.clone())))
}

fn custom_openai(
    clients: ModelClients,
    endpoint: OpenAiEndpoint,
    chatgpt_home: Option<&Path>,
) -> Result<ModelClients, String> {
    if let Some(key) = &endpoint.key {
        check_header(key)?;
    }
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    let models_url = match env(MODELS_URL) {
        Some(url) => url,
        None => models_endpoint(&endpoint.url).map_err(|error| error.to_string())?,
    };
    let mut clients = listing(clients, models_url, endpoint.key.clone())?
        .unlisted_models(nanocode::HarnessFamily::Codex)
        .custom_openai(endpoint.clone());
    if let Some(home) = chatgpt_home
        && signed_in_to_chatgpt(
            home,
            endpoint
                .key
                .as_ref()
                .map_or("the configured endpoint", |key| key.source.as_str()),
        )?
    {
        let auth = nanocode::codex::auth::load_chatgpt_home_account_from(home, None)
            .map_err(|error| error.to_string())?;
        clients = clients.native_openai(move || nanocode::OpenAi::builder(auth.clone()));
    }
    let auth = match endpoint.key {
        Some(key) => nanocode::codex::OpenAiAuth::api_key(key.secret),
        None => nanocode::codex::OpenAiAuth::gateway_managed(),
    };
    if endpoint.format == ApiFormat::OpenAiChat {
        let url = endpoint.url;
        return Ok(clients.openai(move || {
            nanocode::OpenAi::builder(auth.clone())
                .chat_gateway(ChatGateway::custom(url.clone()))
                .custom_model_function_tools()
        }));
    }
    let base = endpoint
        .format
        .api_base_url(&endpoint.url)
        .map_err(|error| error.to_string())?;
    let http = no_redirect_http_client()?;
    Ok(clients.openai(move || {
        nanocode::OpenAi::builder(auth.clone())
            .api_base_url(base.clone())
            .custom_model_function_tools()
            .http_client(http.clone())
            .transport(ResponsesTransport::Https)
    }))
}

pub(crate) fn no_redirect_http_client() -> Result<nanocode_http::Client, String> {
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    nanocode_http::Client::builder()
        .redirect(nanocode_http::redirect::Policy::none())
        .default_headers(nanocode_http::accept_encoding(HeaderMap::new()))
        .build()
        .map_err(|error| error.to_string())
}

fn forget(path: &Path) -> Result<(), String> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

fn listing(
    clients: ModelClients,
    url: String,
    key: Option<Credential>,
) -> Result<ModelClients, String> {
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    let listing = crate::host::Listing::default();
    let filled = std::sync::Arc::clone(&listing);
    let listed_url = url.clone();
    std::thread::Builder::new()
        .name("nanocode-models".to_owned())
        .spawn(move || drop(filled.set(list(&listed_url, key.as_ref()))))
        .map_err(|error| format!("failed to start listing models from {url}: {error}"))?;
    Ok(clients.listing(url, listing))
}

fn check_header(credential: &Credential) -> Result<(), String> {
    HeaderValue::from_str(&credential.secret)
        .map(drop)
        .map_err(|error| format!("{}: {error}", credential.source))
}

pub(crate) fn claude_openai(
    clients: &ModelClients,
) -> Result<Option<(String, Option<String>)>, String> {
    let route = match clients.custom_openai_endpoint() {
        Some(endpoint) => OpenAi::Custom(endpoint.clone()),
        None if clients.has_session_endpoint() => OpenAi::Unset(None),
        None => resolve::openai(&Flags::default(), &env, &|_| Ok(None))?,
    };
    Ok(match route {
        OpenAi::Unset(_) => None,
        OpenAi::Custom(endpoint) if endpoint.format == ApiFormat::OpenAiChat => None,
        OpenAi::Custom(endpoint) => Some((endpoint.url, endpoint.key.map(|key| key.secret))),
        OpenAi::Official { key, .. } => {
            let official = nanocode::codex::OpenAiAuthMode::ApiKey.default_api_base_url();
            let url = ApiFormat::OpenAiResponses
                .endpoint(official)
                .map_err(|error| error.to_string())?;
            Some((url, Some(key.secret)))
        }
    })
}

pub(crate) fn anthropic_bearer_source(clients: &ModelClients) -> Option<String> {
    let endpoint = match clients.custom_claude_endpoint() {
        Some(endpoint) => Some(endpoint.clone()),
        None if clients.has_session_endpoint() => return None,
        None => resolve::anthropic(&env).ok().flatten(),
    };
    endpoint
        .and_then(|endpoint| endpoint.credential)
        .filter(|(scheme, _)| *scheme == AnthropicScheme::Bearer)
        .map(|(_, key)| key.source)
}

pub(crate) fn codex_anthropic(
    clients: &ModelClients,
) -> Result<Option<(String, Option<String>)>, String> {
    let endpoint = match clients.custom_claude_endpoint() {
        Some(endpoint) => Some(endpoint.clone()),
        None if clients.has_session_endpoint() => return Ok(None),
        None => resolve::anthropic(&env)?,
    };
    Ok(match endpoint {
        Some(endpoint) => match endpoint.credential {
            Some((AnthropicScheme::Bearer, _)) => None,
            Some((AnthropicScheme::ApiKey, key)) => Some((endpoint.url, Some(key.secret))),
            None => Some((endpoint.url, None)),
        },
        None => anthropic_api_key().map(|key| {
            let url = nanocode::claude::ANTHROPIC_MESSAGES_URL.to_owned();
            (url, Some(key.secret))
        }),
    })
}

fn anthropic_api_key() -> Option<Credential> {
    ANTHROPIC_CREDENTIALS
        .iter()
        .filter(|(_, scheme)| *scheme == AnthropicScheme::ApiKey)
        .find_map(|(name, _)| {
            env(name).map(|secret| Credential {
                source: (*name).to_owned(),
                secret,
            })
        })
}

fn signed_in_to_chatgpt(home: &Path, key: &str) -> Result<bool, String> {
    let path = nanocode::codex::auth::chatgpt_auth_file(home);
    if !path
        .try_exists()
        .map_err(|error| format!("{}: {error}", path.display()))?
    {
        return Ok(false);
    }
    let ready = nanocode::codex::auth::load_chatgpt_auth(&path)
        .map_err(|error| error.to_string())
        .and_then(|auth| auth.validate().map_err(|error| error.to_string()));
    match ready {
        Ok(()) => Ok(true),
        Err(error) => {
            eprintln!(
                "nanocode: the ChatGPT sign-in in {} is unusable ({error}); using {key}",
                path.display()
            );
            Ok(false)
        }
    }
}

fn anthropic(clients: ModelClients, home: &Path) -> Result<ModelClients, String> {
    if clients.supplies_claude() {
        return Ok(clients);
    }
    if crate::vertex_claude::enabled() {
        let vertex = crate::vertex_claude::VertexClaude::from_env()?;
        let url = vertex.messages_url();
        let clients = clients.unlisted_models(nanocode::HarnessFamily::Claude);
        let http = nanocode::claude::ClaudeClient::http_client();
        return Ok(clients.claude(move || {
            nanocode::claude::ClaudeClient::with_auth_headers(
                http.clone(),
                url.clone(),
                nanocode_http::types::header::HeaderMap::new(),
            )
            .with_http_layer(vertex.clone())
        }));
    }
    match resolve::anthropic(&env)? {
        Some(endpoint) => custom_anthropic(clients, endpoint),
        None => behind_login(clients, home),
    }
}

fn custom_anthropic(
    clients: ModelClients,
    endpoint: AnthropicEndpoint,
) -> Result<ModelClients, String> {
    let mut headers = HeaderMap::new();
    if let Some((scheme, credential)) = &endpoint.credential {
        let (name, value) = match scheme {
            AnthropicScheme::ApiKey => (
                HeaderName::from_static("x-api-key"),
                credential.secret.clone(),
            ),
            AnthropicScheme::Bearer => (AUTHORIZATION, format!("Bearer {}", credential.secret)),
        };
        let mut value = HeaderValue::from_str(&value)
            .map_err(|error| format!("{}: {error}", credential.source))?;
        value.set_sensitive(true);
        headers.insert(name, value);
    }
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    let http = nanocode::claude::ClaudeClient::custom_endpoint_http_client();
    let url = endpoint.url.clone();
    Ok(clients
        .unlisted_models(nanocode::HarnessFamily::Claude)
        .with_custom_claude_endpoint(endpoint)
        .claude(move || {
            nanocode::claude::ClaudeClient::with_auth_headers(
                http.clone(),
                url.clone(),
                headers.clone(),
            )
            .with_custom_endpoint()
        }))
}

fn behind_login(clients: ModelClients, home: &Path) -> Result<ModelClients, String> {
    let path = home.join(SAVED_ANTHROPIC_API_KEY);
    let (name, key) = match anthropic_api_key().map(|key| (key.source, key.secret)) {
        Some((name, key)) => {
            nanocode_http::types::header::HeaderValue::from_str(&key)
                .map_err(|error| format!("{name}: {error}"))?;
            if let Err(error) = remember(&path, &key) {
                eprintln!(
                    "nanocode: could not save {name} to {}: {error}",
                    path.display()
                );
            }
            (name, key)
        }
        None => match saved(&path)? {
            Some(key) => (path.display().to_string(), key),
            None => return Ok(clients),
        },
    };
    nanocode_http::types::header::HeaderValue::from_str(&key)
        .map_err(|error| format!("{name}: {error}"))?;
    let session_context = std::sync::Arc::new(nanocode_home::SessionContext::from_process_env(
        home.to_path_buf(),
        nanocode_home::SessionSettings::default(),
        nanocode_home::SessionShell::Disabled,
        None,
    ));
    Ok(clients.claude(move || {
        nanocode::claude::ClaudeClient::subscription_or_key(
            &key,
            std::sync::Arc::clone(&session_context),
        )
        .expect("the Anthropic API key was checked when the clients were built")
    }))
}

pub(crate) fn saved(path: &Path) -> Result<Option<String>, String> {
    use std::io::Read as _;
    if !path
        .try_exists()
        .map_err(|error| format!("{}: {error}", path.display()))?
    {
        return Ok(None);
    }
    let mut key = String::new();
    #[cfg(unix)]
    let mut file = nanocode_home::private::open(path).map_err(|error| error.to_string())?;
    #[cfg(not(unix))]
    let mut file =
        std::fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    file.read_to_string(&mut key)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let key = key.trim();
    if key.is_empty() {
        return Err(format!("{} is empty; delete it", path.display()));
    }
    Ok(Some(key.to_owned()))
}

pub(crate) fn remember(path: &Path, key: &str) -> Result<(), String> {
    if saved(path).ok().flatten().as_deref() == Some(key) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    #[cfg(unix)]
    return nanocode_home::private::replace(path, key.as_bytes())
        .map_err(|error| error.to_string());
    #[cfg(not(unix))]
    std::fs::write(path, key).map_err(|error| format!("{}: {error}", path.display()))
}

fn list(url: &str, key: Option<&Credential>) -> Result<crate::host::Listed, String> {
    let ids = fetch_models(url, key)?;
    if ids.is_empty() {
        return Err(format!("{url} listed no models"));
    }
    Ok(crate::host::Listed {
        models: ids
            .iter()
            .map(|(id, _)| nanocode::Model::Custom(nanocode::CustomModel::new(id)))
            .collect(),
        windows: ids
            .iter()
            .filter_map(|(id, window)| {
                match (
                    id.parse::<nanocode::Model>(),
                    id.parse::<nanocode::ClaudeModel>(),
                ) {
                    (Ok(model), Err(_)) if model.is_custom() => {
                        window.map(|tokens| (model, tokens))
                    }
                    _ => None,
                }
            })
            .collect(),
    })
}

fn fetch_models(url: &str, key: Option<&Credential>) -> Result<Vec<(String, Option<u64>)>, String> {
    #[derive(serde::Deserialize)]
    struct List {
        data: Vec<Entry>,
    }
    #[derive(serde::Deserialize)]
    struct Entry {
        id: String,
        context_window: Option<u64>,
    }
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| error.to_string())?;
    runtime.block_on(async {
        let client = nanocode_http::Client::builder()
            .redirect(nanocode_http::redirect::Policy::none())
            .default_headers(nanocode_http::accept_encoding(HeaderMap::new()))
            .build()
            .map_err(|error| error.to_string())?;
        let mut request = client.get(url).timeout(LIST_TIMEOUT);
        if let Some(key) = key {
            request = request.bearer_auth(&key.secret);
        }
        let response = request
            .send()
            .await
            .map(nanocode_http::decode_flate_response)
            .map_err(|error| {
                format!(
                    "failed to list models from {url}: {}",
                    nanocode_http::error_detail(&error)
                )
            })?;
        let status = response.status();
        if matches!(
            status,
            nanocode_http::StatusCode::UNAUTHORIZED
                | nanocode_http::StatusCode::FORBIDDEN
        ) {
            return Err(match key {
                Some(key) => format!(
                    "{url} refused the key in {} (HTTP {status}); set a valid key or another base URL",
                    key.source
                ),
                None => format!(
                    "{url} needs a key (HTTP {status}); set NANOCODE_OPENAI_API_KEY or OPENAI_API_KEY"
                ),
            });
        }
        if !status.is_success() {
            return Err(format!("failed to list models from {url}: HTTP {status}"));
        }
        let list: List = response
            .json()
            .await
            .map_err(|error| format!("{url} did not return an OpenAI model list: {error}"))?;
        let mut ids = Vec::new();
        for entry in list.data {
            let id = entry.id.trim();
            if !id.is_empty() && !ids.iter().any(|(known, _): &(String, _)| known == id) {
                ids.push((id.to_owned(), entry.context_window));
            }
        }
        Ok(ids)
    })
}
