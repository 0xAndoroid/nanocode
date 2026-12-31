use std::sync::Arc;

use nanocode::{
    OpenAi,
    claude::{ClaudeClient, Message, MessagesRequest, Role},
};
use nanocode_backend_codex::client::{
    CustomModel, Model, OpenAiAuth,
    transport::{
        ApiFormat, ChatGateway, EndpointError,
        host::{
            ConnectedHost, HostConnectRequest, HostError, HostFuture, HostHttpResponse,
            HostTransport,
        },
        models_endpoint,
    },
};
use nanocode_http::types::header::{HeaderMap, HeaderValue};
use nanocode_sync::{Atom, Slot};
use serde_json::{Value, json};

use super::{WireParityMutation, WireParityStats};
use crate::{
    endpoint_resolve::{
        self as resolve, AnthropicEndpoint, AnthropicScheme, Credential, Flags, OpenAiEndpoint,
        SessionEndpoint,
    },
    executor::{Clock, Ended, Executor},
    host,
    rng::{Rng, fnv},
};

const LOOPBACK: &str = "127.0.0.1:3201";
const REMOTE: &str = "models.example.com";
const VERSIONED: [(ApiFormat, &str); 3] = [
    (ApiFormat::OpenAiChat, "/v1/chat/completions"),
    (ApiFormat::OpenAiResponses, "/v1/responses"),
    (ApiFormat::Anthropic, "/v1/messages"),
];

fn absolute(scheme: &str, rest: &str) -> String {
    [&format!("{scheme}:"), "", rest].join("/")
}

fn expect<T: PartialEq + std::fmt::Debug>(name: &str, got: &T, wanted: &T) -> Result<(), String> {
    if got == wanted {
        Ok(())
    } else {
        Err(format!(
            "custom endpoint {name}: got {got:?}, expected {wanted:?}"
        ))
    }
}

fn normalized(
    format: ApiFormat,
    leaf: &str,
    url: &str,
    mutation: WireParityMutation,
) -> Result<String, EndpointError> {
    if mutation == WireParityMutation::CustomEndpointPathDoubled {
        return Ok(format!("{}{leaf}", url.trim_end_matches('/')));
    }
    if mutation == WireParityMutation::CustomEndpointVersionForced && url.ends_with("/v4") {
        return Ok(format!("{url}{leaf}"));
    }
    format.endpoint(url)
}

fn check_urls(mutation: WireParityMutation) -> Result<(), String> {
    for (scheme, host) in [
        ("http", LOOPBACK),
        ("http", "localhost:8080"),
        ("http", "[::1]:8080"),
        ("http", "127.8.9.10"),
        ("http", "192.168.1.5:11434"),
        ("http", REMOTE),
        ("https", REMOTE),
        ("https", "v1"),
    ] {
        for prefix in ["", "/anthropic", "/api/proxy", "/api/paas/v4"] {
            let root = absolute(scheme, &format!("{host}{prefix}"));
            for (format, leaf) in VERSIONED {
                let bare = match format {
                    ApiFormat::Anthropic => "/v1",
                    _ if prefix.is_empty() => "/v1",
                    _ => "",
                };
                let last = leaf.trim_start_matches("/v1");
                let unversioned = format!("{root}{bare}{last}");
                let versioned = format!("{root}{leaf}");
                for (suffix, wanted) in [
                    ("", &unversioned),
                    ("/", &unversioned),
                    ("///", &unversioned),
                    ("/v1", &versioned),
                    ("/v1/", &versioned),
                    (leaf, &versioned),
                    (&format!("{leaf}/"), &versioned),
                ] {
                    let url = format!("{root}{suffix}");
                    let got = normalized(format, leaf, &url, mutation);
                    expect(&url, &got, &Ok(wanted.clone()))?;
                }
                let base = Ok(format!("{root}{bare}"));
                expect("API base", &format.api_base_url(&root), &base)?;
            }
            let bare = if prefix.is_empty() { "/v1" } else { "" };
            for (suffix, version) in [
                ("", bare),
                ("/", bare),
                ("/v1", "/v1"),
                ("/v1/models", "/v1"),
                ("/v1/models/", "/v1"),
                ("/v1/chat/completions", "/v1"),
                ("/v1/responses", "/v1"),
            ] {
                let url = format!("{root}{suffix}");
                let models = Ok(format!("{root}{version}/models"));
                expect(&url, &models_endpoint(&url), &models)?;
            }
        }
    }
    Ok(())
}

fn check_rejections() -> Result<(), String> {
    let malformed = [
        (absolute("ftp", REMOTE), EndpointError::Scheme),
        (absolute("ws", LOOPBACK), EndpointError::Scheme),
        (REMOTE.to_owned(), EndpointError::NotAbsolute),
        ("/v1".to_owned(), EndpointError::NotAbsolute),
        (String::new(), EndpointError::NotAbsolute),
        (absolute("https", ""), EndpointError::NotAbsolute),
        (
            absolute("https", "models.example.com:port"),
            EndpointError::NotAbsolute,
        ),
        (
            absolute("https", "user:pass@models.example.com"),
            EndpointError::Credentials,
        ),
        (
            absolute("http", "user@127.0.0.1"),
            EndpointError::Credentials,
        ),
        (
            absolute("https", "models.example.com/v1?key=1"),
            EndpointError::Query,
        ),
        (
            absolute("https", "models.example.com/v1#top"),
            EndpointError::Fragment,
        ),
    ];
    for (url, wanted) in malformed {
        for format in ApiFormat::ALL {
            expect(&url, &format.endpoint(&url), &Err(wanted))?;
        }
        expect(&url, &models_endpoint(&url), &Err(wanted))?;
    }
    for (format, _) in VERSIONED {
        for (other, leaf) in VERSIONED {
            if other != format {
                let url = absolute("https", &format!("{REMOTE}{leaf}"));
                let wanted = Err(EndpointError::FormatMismatch(format));
                expect(&url, &format.endpoint(&url), &wanted)?;
            }
        }
    }
    Ok(())
}

#[derive(Clone)]
struct Captured {
    endpoint: String,
    headers: HeaderMap,
    body: Value,
}

#[derive(Clone, Default)]
struct Capture(Arc<Atom<Option<Captured>>>);

impl HostTransport for Capture {
    fn connect<'a>(
        &'a self,
        _request: HostConnectRequest<'a>,
    ) -> HostFuture<'a, Result<ConnectedHost, HostError>> {
        Box::pin(async { Err(HostError::new("a chat endpoint opens no socket")) })
    }

    fn http<'a>(
        &'a self,
        request: HostConnectRequest<'a>,
        body: &'a str,
    ) -> HostFuture<'a, Result<HostHttpResponse, HostError>> {
        Box::pin(async move {
            let captured = Captured {
                endpoint: request.endpoint().to_owned(),
                headers: request.http_headers()?,
                body: serde_json::from_str(body)
                    .map_err(|error| HostError::new(format!("chat body: {error}")))?,
            };
            self.0.set(Some(captured));
            Err(HostError::new("the request was captured"))
        })
    }

    fn sleep<'a>(
        &'a self,
        _session_id: &'a str,
        duration: std::time::Duration,
    ) -> HostFuture<'a, ()> {
        Box::pin(nanocode_platform::sleep(duration))
    }
}

fn simulated(
    seed: u64,
    future: impl Future<Output = Result<(), String>> + 'static,
) -> Result<(), String> {
    let clock = Arc::new(Clock::new());
    let outcome = Arc::new(Slot::new(None));
    let filled = Arc::clone(&outcome);
    let ended = host::entered(seed, &clock, || {
        let mut executor = Executor::new(
            Arc::clone(&clock),
            Rng::derive(seed, "custom_endpoint_executor"),
        );
        let task = Box::pin(async move {
            let _ = filled.put(future.await);
        });
        executor.run(vec![task], None)
    });
    match ended {
        Ended::Finished => outcome
            .take()
            .unwrap_or_else(|| Err("the check left no outcome".to_owned())),
        Ended::Crashed | Ended::Stuck => Err("the check did not finish".to_owned()),
    }
}

fn chat_request(
    seed: u64,
    model: Model,
    key: Option<&'static str>,
    mutation: WireParityMutation,
) -> Result<Captured, String> {
    let capture = Capture::default();
    let transport = capture.clone();
    let base = absolute("http", LOOPBACK);
    simulated(seed, async move {
        let gateway = if mutation == WireParityMutation::CustomChatVendorFields {
            ChatGateway::opencode_go()
        } else {
            ChatGateway::custom(base.clone())
        };
        let auth = key.map_or_else(OpenAiAuth::gateway_managed, OpenAiAuth::api_key);
        let mut session = OpenAi::builder(auth)
            .model(model)
            .chat_gateway(gateway)
            .api_base_url(base)
            .host_transport(transport)
            .build()
            .map_err(|error| format!("custom chat client: {error}"))?
            .instructions("Custom endpoint")
            .prompt_cache_key("custom-endpoint-key")
            .build()
            .map_err(|error| format!("custom chat session: {error}"))?;
        match session.turn().create("hi").await {
            Ok(_) => Err("a captured request has no reply".to_owned()),
            Err(_) => Ok(()),
        }
    })?;
    Option::clone(&capture.0.get()).ok_or_else(|| "the chat turn sent no request".to_owned())
}

fn check_chat(seed: u64, mutation: WireParityMutation, digest: &mut u64) -> Result<(), String> {
    for (model, wire_model) in [
        (
            Model::Custom(CustomModel::new("qwen2.5:32b")),
            "qwen2.5:32b",
        ),
        (
            Model::Custom(CustomModel::new("local/model")),
            "local/model",
        ),
        (Model::Astra62, "gpt-6.2-astra"),
    ] {
        for key in [None, Some("local-key")] {
            let sent = chat_request(seed, model, key, mutation)?;
            let endpoint = absolute("http", &format!("{LOOPBACK}/v1/chat/completions"));
            expect("chat URL", &sent.endpoint, &endpoint)?;
            expect("wire model", &sent.body["model"], &json!(wire_model))?;
            for field in ["prompt_cache_key", "prompt_cache_retention", "provider"] {
                expect(field, &sent.body.get(field), &None)?;
            }
            for name in [
                "x-title",
                "x-opencode-session",
                "x-session-affinity",
                "session-id",
                "x-codex-beta-features",
                "x-openai-internal-codex-responses-lite",
            ] {
                expect(name, &sent.headers.get(name), &None)?;
            }
            let bearer = key
                .map(|key| HeaderValue::from_str(&format!("Bearer {key}")))
                .transpose()
                .map_err(|error| error.to_string())?;
            let authorization = sent.headers.get("authorization");
            expect("authorization", &authorization, &bearer.as_ref())?;
            *digest = fnv(*digest, sent.body.to_string().as_bytes());
        }
    }
    Ok(())
}

fn check_chat_configuration() -> Result<(), String> {
    let build = |base: String, model: &str| {
        OpenAi::builder(OpenAiAuth::gateway_managed())
            .chat_gateway(ChatGateway::custom(base).wire_model(model))
            .build()
            .map(drop)
            .map_err(|error| error.to_string())
    };
    let local = absolute("http", LOOPBACK);
    build(local.clone(), &"m".repeat(256))?;
    for (base, model) in [
        (absolute("https", "user:pass@models.example.com"), "model"),
        (format!("{local}/v1/responses"), "model"),
        (local.clone(), ""),
        (local.clone(), "two words"),
        (local.clone(), "bell\u{7}"),
        (local, &"m".repeat(257)),
    ] {
        if build(base.clone(), model).is_ok() {
            return Err(format!(
                "ChatGateway::custom accepted base {base:?} with model {model:?}"
            ));
        }
    }
    if OpenAi::builder(OpenAiAuth::gateway_managed())
        .chat_gateway(ChatGateway::openrouter())
        .build()
        .is_ok()
    {
        return Err("a vendor gateway accepted keyless authentication".to_owned());
    }
    Ok(())
}

fn check_claude(mutation: WireParityMutation) -> Result<(), String> {
    let mut headers = HeaderMap::new();
    headers.insert("anthropic-beta", HeaderValue::from_static("caller-beta"));
    let native = ClaudeClient::with_auth_headers(
        ClaudeClient::http_client(),
        absolute("http", &format!("{LOOPBACK}/v1/messages")),
        HeaderMap::new(),
    );
    let request = MessagesRequest {
        model: "claude-opus-5-5".to_owned(),
        max_tokens: 4096,
        cache_control: None,
        output_config: None,
        speed: None,
        tool_choice: None,
        thinking: Some(json!({"type": "enabled", "budget_tokens": 2048})),
        context_management: None,
        compaction: None,
        diagnostics: None,
        system: None,
        messages: Vec::new(),
        container: None,
        tools: Vec::new(),
        effort_updates: false,
    };
    let wire = native
        .prepare_wire(&request, &[Message::text(Role::User, "hi")], true)
        .map_err(|error| format!("custom Claude wire: {error}"))?;
    let sent = |client: &ClaudeClient| {
        client
            .wire_headers(headers.clone(), &wire, false)
            .map_err(|error| format!("custom Claude headers: {error}"))
    };
    if !sent(&native)?.contains_key("anthropic-beta") {
        return Err("a native Claude client dropped its anthropic-beta header".to_owned());
    }
    let mut custom = sent(&native.clone().with_custom_endpoint())?;
    if mutation == WireParityMutation::CustomClaudeBetaDropped {
        custom.remove("anthropic-beta");
    }
    let native = sent(&native)?;
    let beta = native.get("anthropic-beta");
    expect("anthropic-beta", &custom.get("anthropic-beta"), &beta)?;
    for (name, value) in [
        ("anthropic-version", "2023-06-01"),
        ("content-type", "application/json"),
    ] {
        expect(
            name,
            &custom.get(name),
            &Some(&HeaderValue::from_static(value)),
        )?;
    }
    for name in ["authorization", "x-api-key"] {
        expect(name, &custom.get(name), &None)?;
    }
    Ok(())
}

fn credential(source: &str, secret: &str) -> Credential {
    Credential {
        source: source.to_owned(),
        secret: secret.to_owned(),
    }
}

fn unread(name: &str) -> Result<Option<Credential>, String> {
    Err(format!(
        "read the saved {name} for an endpoint this run named"
    ))
}

fn check_session(mutation: WireParityMutation) -> Result<(), String> {
    let local = absolute("http", LOOPBACK);
    let named = |name: &str| match name {
        "OPENAI_BASE_URL" | "ANTHROPIC_BASE_URL" => Some(absolute("https", REMOTE)),
        "OPENAI_API_KEY" => Some("openai".to_owned()),
        "NANOCODE_ANTHROPIC_AUTH_TOKEN" => Some("token".to_owned()),
        "ANTHROPIC_API_KEY" => Some("anthropic".to_owned()),
        _ => None,
    };
    let flags = |api_format| Flags {
        base_url: Some(&local),
        api_format,
        gateway: false,
    };
    if mutation == WireParityMutation::CustomEndpointReadsSavedKey {
        resolve::openai(&Flags::default(), &|_| None, &unread)?;
    }
    for (format, leaf) in VERSIONED {
        let url = format!("{local}{leaf}");
        let wanted = match format {
            ApiFormat::Anthropic => SessionEndpoint::Anthropic(AnthropicEndpoint {
                url,
                credential: Some((
                    AnthropicScheme::Bearer,
                    credential("NANOCODE_ANTHROPIC_AUTH_TOKEN", "token"),
                )),
            }),
            ApiFormat::OpenAiChat | ApiFormat::OpenAiResponses => {
                SessionEndpoint::OpenAi(OpenAiEndpoint {
                    format,
                    url,
                    key: Some(credential("OPENAI_API_KEY", "openai")),
                })
            }
        };
        let got = resolve::session(&flags(Some(format)), &named)?;
        expect("session endpoint", &got, &Some(wanted))?;
    }
    if resolve::session(&flags(None), &named).is_ok() {
        return Err("--base-url was accepted without an API format".to_owned());
    }
    let gateway = Flags {
        gateway: true,
        ..flags(Some(ApiFormat::OpenAiChat))
    };
    if resolve::session(&gateway, &named).is_ok() {
        return Err("--base-url was accepted with --gateway".to_owned());
    }
    Ok(())
}

fn check_environment() -> Result<(), String> {
    let (first, second) = (absolute("https", "first"), absolute("https", "second"));
    let both = |name: &str| match name {
        "NANOCODE_OPENAI_BASE_URL" | "NANOCODE_ANTHROPIC_BASE_URL" => Some(first.clone()),
        "OPENAI_BASE_URL" | "ANTHROPIC_BASE_URL" => Some(second.clone()),
        _ => None,
    };
    let generic = |name: &str| both(name).filter(|_| !name.starts_with("NANOCODE_"));
    let chat = |name: &str| match name {
        "NANOCODE_API_FORMAT" => Some("openai-chat".to_owned()),
        name => both(name),
    };
    let default = Flags::default();
    let custom = |format, base: &str, leaf| {
        resolve::OpenAi::Custom(OpenAiEndpoint {
            format,
            url: format!("{base}{leaf}"),
            key: None,
        })
    };
    let responses = |base: &str| custom(ApiFormat::OpenAiResponses, base, "/v1/responses");
    let got = resolve::openai(&default, &both, &unread)?;
    expect("NANOCODE_OPENAI_BASE_URL", &got, &responses(&first))?;
    let got = resolve::openai(&default, &generic, &unread)?;
    expect("OPENAI_BASE_URL", &got, &responses(&second))?;
    let got = resolve::openai(&default, &chat, &unread)?;
    let wanted = custom(ApiFormat::OpenAiChat, &first, "/v1/chat/completions");
    expect("NANOCODE_API_FORMAT", &got, &wanted)?;
    for (environment, base) in [
        (&both as resolve::Environment<'_>, &first),
        (&generic, &second),
    ] {
        let wanted = AnthropicEndpoint {
            url: format!("{base}/v1/messages"),
            credential: None,
        };
        let got = resolve::anthropic(environment)?;
        expect("Anthropic base URL", &got, &Some(wanted))?;
    }
    let anthropic = Flags {
        api_format: Some(ApiFormat::Anthropic),
        ..default
    };
    if resolve::openai(&anthropic, &|_| None, &|_| Ok(None)).is_ok() {
        return Err("--api-format anthropic was accepted without an endpoint".to_owned());
    }
    Ok(())
}

fn check_saved() -> Result<(), String> {
    let base = absolute("https", REMOTE);
    let saved = |name: &str| {
        Ok(match name {
            resolve::SAVED_OPENAI_BASE_URL => Some(credential(name, &base)),
            resolve::SAVED_OPENAI_API_KEY => Some(credential(name, "saved")),
            _ => None,
        })
    };
    let got = resolve::openai(&Flags::default(), &|_| None, &saved)?;
    let wanted = resolve::OpenAi::Custom(OpenAiEndpoint {
        format: ApiFormat::OpenAiResponses,
        url: format!("{base}/v1/responses"),
        key: Some(credential(resolve::SAVED_OPENAI_API_KEY, "saved")),
    });
    expect("saved endpoint", &got, &wanted)?;
    let keyed = |name: &str| (name == "OPENAI_API_KEY").then(|| "key".to_owned());
    let got = resolve::openai(&Flags::default(), &keyed, &saved)?;
    let wanted = resolve::OpenAi::Official {
        key: credential("OPENAI_API_KEY", "key"),
        remember: true,
    };
    expect("env key ignores saved base", &got, &wanted)
}

pub fn check(
    seed: u64,
    mutation: WireParityMutation,
    stats: &mut WireParityStats,
    digest: &mut u64,
) -> Result<(), String> {
    check_urls(mutation)?;
    check_rejections()?;
    check_chat(seed, mutation, digest)?;
    check_chat_configuration()?;
    simulated(seed, async move { check_claude(mutation) })?;
    check_session(mutation)?;
    check_environment()?;
    check_saved()?;
    stats.prefix_checks += 1;
    Ok(())
}
