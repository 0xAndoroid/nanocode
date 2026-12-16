use std::sync::Arc;

use nanocode::{ClaudeModel, HarnessFamily, Model, ModelSelection};

const KEY: &str = "OPENROUTER_API_KEY";
const SAVED_KEY: &str = "openrouter-api-key";
const MODELS_URL: &str = "https://openrouter.ai/api/v1/models";
const MESSAGES_URL: &str = "https://openrouter.ai/api/v1/messages";
const MESSAGES: &str = "/api/v1/messages";
const RESPONSES: &str = "/api/v1/responses";
const ANTHROPIC: &str = "anthropic/";
const OPENAI: &str = "openai/";
const TITLE: &str = "Nanocode";
const URL: &str = "https://nanocode.xyz";
const LIST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Api {
    Responses,
    Messages,
}

pub(crate) struct Offer {
    id: String,
    name: String,
    api: Api,
    window: Option<u64>,
}

type Listing = Arc<nanocode_sync::SetOnce<Result<Vec<Offer>, String>>>;

#[derive(Clone)]
pub(crate) struct OpenRouter {
    key: Arc<str>,
    listing: Listing,
}

impl OpenRouter {
    pub(crate) const NAME: &str = "openrouter";
    pub(crate) const PREFIX: &str = "openrouter/";
    pub(crate) const ABOUT: &str = "models OpenRouter serves on your OpenRouter API key";

    pub(crate) fn responses(&self) -> nanocode::codex::OpenAiBuilder {
        nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key(Arc::clone(&self.key)))
            .responses_gateway(
                nanocode::codex::transport::ResponsesGateway::openrouter()
                    .app_title(TITLE)
                    .app_url(URL),
            )
    }

    pub(crate) fn claude(&self) -> Result<nanocode::claude::ClaudeClient, String> {
        use nanocode_http::types::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
        let mut headers = HeaderMap::new();
        let mut bearer = HeaderValue::from_str(&format!("Bearer {}", self.key))
            .map_err(|error| format!("{KEY}: {error}"))?;
        bearer.set_sensitive(true);
        headers.insert(AUTHORIZATION, bearer);
        headers.insert(
            HeaderName::from_static("x-openrouter-title"),
            HeaderValue::from_static(TITLE),
        );
        headers.insert(
            HeaderName::from_static("http-referer"),
            HeaderValue::from_static(URL),
        );
        Ok(nanocode::claude::ClaudeClient::with_auth_headers(
            nanocode::claude::ClaudeClient::http_client(),
            MESSAGES_URL.to_owned(),
            headers,
        ))
    }

    pub(crate) async fn load(&self) -> Result<(), String> {
        self.listing
            .wait()
            .await
            .as_ref()
            .map(drop)
            .map_err(Clone::clone)
    }

    fn offers(&self) -> Result<&[Offer], String> {
        match self.listing.get() {
            None => Err(format!("listing OpenRouter models from {MODELS_URL}…")),
            Some(Err(error)) => Err(error.clone()),
            Some(Ok(offers)) => Ok(offers),
        }
    }

    pub(crate) fn window(&self, id: &str) -> Option<u64> {
        self.offers()
            .ok()?
            .iter()
            .find(|offer| offer.id == id)?
            .window
    }

    pub(crate) fn model(&self, id: &str) -> Result<ModelSelection, String> {
        if id.is_empty() {
            return Err(format!(
                "name a model after {}, such as {}z-ai/glm-5.3 ('nanocode models' lists them)",
                Self::PREFIX,
                Self::PREFIX
            ));
        }
        let offers = self.offers()?;
        offers
            .iter()
            .find(|offer| offer.id == id || Self::selection(offer).as_str() == id)
            .map(Self::selection)
            .ok_or_else(|| {
                format!(
                    "OpenRouter serves no agent model {id:?}; 'nanocode models' lists the {} it serves",
                    offers.len()
                )
            })
    }

    fn selection(offer: &Offer) -> ModelSelection {
        match offer.api {
            Api::Messages => match offer
                .id
                .strip_prefix(ANTHROPIC)
                .map(|name| name.replace('.', "-"))
                .and_then(|name| {
                    name.parse::<ClaudeModel>()
                        .ok()
                        .filter(|model| model.as_str() == name)
                }) {
                Some(model) => ModelSelection::Claude(model),
                None => ModelSelection::new(HarnessFamily::Claude, &offer.id),
            },
            Api::Responses => match offer.id.strip_prefix(OPENAI).and_then(|name| {
                Model::known(name)
                    .filter(|model| Model::ALL.contains(model) && model.as_str() == name)
            }) {
                Some(model) => ModelSelection::Codex(model),
                None => ModelSelection::Codex(Model::Custom(nanocode::CustomModel::new(&offer.id))),
            },
        }
    }

    pub(crate) fn group(&self) -> Result<Vec<(ModelSelection, Option<String>)>, String> {
        Ok(self
            .offers()?
            .iter()
            .map(|offer| {
                let api = match offer.api {
                    Api::Responses => "responses",
                    Api::Messages => "messages",
                };
                let about = [
                    (offer.name != offer.id).then(|| offer.name.clone()),
                    Some(api.to_owned()),
                ]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" · ");
                (Self::selection(offer), Some(about))
            })
            .collect())
    }
}

fn env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

pub fn apply(clients: crate::host::ModelClients) -> Result<crate::host::ModelClients, String> {
    let home = nanocode_home::AgentHome::from_env().map_err(|error| error.to_string())?;
    let path = home.nanocode_home().join(SAVED_KEY);
    let key = match env(KEY) {
        Some(key) => {
            if let Err(error) = crate::custom_endpoint::remember(&path, &key) {
                eprintln!(
                    "nanocode: could not save {KEY} to {}: {error}",
                    path.display()
                );
            }
            key
        }
        None => match crate::custom_endpoint::saved(&path)? {
            Some(key) => key,
            None => return Ok(clients),
        },
    };
    nanocode_http::types::header::HeaderValue::from_str(&format!("Bearer {key}"))
        .map_err(|error| format!("{KEY}: {error}"))?;
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    let listing = Listing::default();
    let filled = Arc::clone(&listing);
    std::thread::Builder::new()
        .name("nanocode-openrouter".to_owned())
        .spawn(move || drop(filled.set(list())))
        .map_err(|error| format!("failed to start listing OpenRouter models: {error}"))?;
    Ok(clients.openrouter(OpenRouter {
        key: Arc::from(key),
        listing,
    }))
}

fn list() -> Result<Vec<Offer>, String> {
    #[derive(serde::Deserialize)]
    struct List {
        data: Vec<Entry>,
    }
    #[derive(serde::Deserialize)]
    struct Entry {
        id: String,
        name: Option<String>,
        context_length: Option<u64>,
        endpoints: Option<Vec<String>>,
        supported_parameters: Option<Vec<String>>,
    }
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| error.to_string())?;
    let list: List = runtime.block_on(async {
        let response = nanocode_http::client()
            .get(MODELS_URL)
            .timeout(LIST_TIMEOUT)
            .send()
            .await
            .map(nanocode_http::decode_flate_response)
            .map_err(|error| {
                format!(
                    "failed to list OpenRouter models from {MODELS_URL}: {}",
                    nanocode_http::error_detail(&error)
                )
            })?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!(
                "failed to list OpenRouter models from {MODELS_URL}: HTTP {status}"
            ));
        }
        response
            .json()
            .await
            .map_err(|error| format!("{MODELS_URL} did not return a model list: {error}"))
    })?;
    let offers = list
        .data
        .into_iter()
        .filter(|entry| {
            entry
                .supported_parameters
                .iter()
                .flatten()
                .any(|name| name == "tools")
        })
        .filter_map(|entry| {
            let serves = |path: &str| {
                entry
                    .endpoints
                    .iter()
                    .flatten()
                    .any(|endpoint| endpoint == path)
            };
            let api = if entry.id.starts_with(ANTHROPIC) && serves(MESSAGES) {
                Api::Messages
            } else if serves(RESPONSES) {
                Api::Responses
            } else {
                return None;
            };
            Some(Offer {
                name: entry.name.unwrap_or_else(|| entry.id.clone()),
                id: entry.id,
                api,
                window: entry.context_length,
            })
        })
        .collect::<Vec<_>>();
    if offers.is_empty() {
        return Err(format!("{MODELS_URL} lists no agent models"));
    }
    Ok(offers)
}
