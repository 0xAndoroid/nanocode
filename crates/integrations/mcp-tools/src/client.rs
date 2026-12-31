#[cfg(not(target_family = "wasm"))]
use std::process::Stdio;
use std::sync::Arc;

#[cfg(not(target_family = "wasm"))]
use nanocode_http::types::header::PROXY_AUTHORIZATION;
use nanocode_http::types::{HeaderMap, HeaderName, HeaderValue, header::USER_AGENT};
#[cfg(not(target_family = "wasm"))]
use nanocode_io::AsyncReadExt;
use nanocode_mcp::{
    CallToolOutcome, CallToolParams, CallToolResult, Error as SessionError, Implementation,
    Session, Tool,
};
use nanocode_mcp_events::{McpEventSink, McpStateStore};
use nanocode_trace::{Instrument, Span, info_span};
use serde_json::Value;

#[cfg(not(target_family = "wasm"))]
use nanocode_mcp_http::oauth::{
    McpOAuthStore, OAuthMetadataCache, OAuthRuntime, transport_from_credentials,
};
#[cfg(not(target_family = "wasm"))]
use nanocode_mcp_http::streamable_http::BearerSource;
use nanocode_mcp_http::{
    SecretSource, error_chain,
    streamable_http::{self, HttpAuth},
};

#[cfg(not(target_family = "wasm"))]
use super::config::StdioEnvironment;
use super::config::{McpPaymentManagement, McpPaymentProvider, McpServer, McpTransport};
use super::embedded::{Connection, McpEmbeddedTransport};
use super::pagination::{DEFAULT_MCP_PAGINATION_TIMEOUT, collect_paginated};
#[cfg(not(target_family = "wasm"))]
use super::stdio;
use super::{
    McpCallError, McpCallObserver, McpServerError,
    observation::{Attempt, Call, unsent},
};

const MCP_CLIENT_NAME: &str = "nanocode-mcp-client";
const MCP_USER_AGENT: &str = concat!("nanocode-mcp-client/", env!("CARGO_PKG_VERSION"));
#[cfg(not(target_family = "wasm"))]
const MCP_STDERR_CHUNK_BYTES: usize = 8 * 1024;
#[cfg(all(not(target_family = "wasm"), not(windows)))]
const CLEARED_ENVIRONMENT_KEPT: &[&str] = &["PATH", "HOME", "LANG", "TMPDIR"];
#[cfg(windows)]
const CLEARED_ENVIRONMENT_KEPT: &[&str] = &[
    "PATH",
    "PATHEXT",
    "SystemRoot",
    "SystemDrive",
    "windir",
    "ComSpec",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
];

#[cfg(target_family = "wasm")]
pub(crate) enum OAuthRuntime {}

#[cfg(target_family = "wasm")]
impl OAuthRuntime {
    async fn refresh_if_needed(&self) -> Result<(), String> {
        match *self {}
    }
}

pub(crate) type Client = Arc<ClientInner>;

pub(crate) struct ClientInner {
    session: Session,
    oauth: Option<Arc<OAuthRuntime>>,
    observer: Option<Arc<dyn McpCallObserver>>,
    payment: Option<Arc<dyn McpPaymentProvider>>,
    task_inline_wait: Option<std::time::Duration>,
    event_sink: Option<Arc<dyn McpEventSink>>,
    state_store: Option<Arc<dyn McpStateStore>>,
}

const MCP_CREDENTIAL_META_KEY: &str = "org.paymentauth/credential";
pub(crate) const MCP_PAYMENT_REQUIRED_CODE: i64 = -32042;
const MCP_PAYMENT_REQUIRED_META_KEY: &str = "org.paymentauth/payment-required";
const MCP_RECEIPT_META_KEY: &str = "org.paymentauth/receipt";

impl ClientInner {
    pub(crate) const fn session(&self) -> &Session {
        &self.session
    }

    pub(crate) const fn task_inline_wait(&self) -> Option<std::time::Duration> {
        self.task_inline_wait
    }

    pub(crate) fn event_sink(&self) -> Option<Arc<dyn McpEventSink>> {
        self.event_sink.clone()
    }

    pub(crate) fn state_store(&self) -> Option<Arc<dyn McpStateStore>> {
        self.state_store.clone()
    }

    pub(crate) fn instructions(&self) -> Option<String> {
        self.session.server().and_then(|result| result.instructions)
    }

    pub(super) async fn begin(
        &self,
        tool: &str,
        timeout: std::time::Duration,
    ) -> Result<Attempt<'_>, McpCallError> {
        Call::new(self.observer.as_deref(), timeout, timeout)
            .begin(tool)
            .await
            .map_err(unsent)
    }

    pub(crate) async fn call_tool_outcome(
        &self,
        params: CallToolParams,
        timeout: std::time::Duration,
    ) -> Result<CallToolOutcome, McpCallError> {
        let attempt = self.begin(&params.name, timeout).await?;
        let call = attempt.call;
        let request = self
            .session
            .tool_outcome_with_origin(&params, || Ok(()), attempt.observed());
        let first = attempt
            .send(&self.session, params.arguments.as_ref(), request)
            .await;
        self.finish_tool_call(params, first, call).await
    }

    pub(super) async fn finish_tool_call(
        &self,
        params: CallToolParams,
        first: Result<CallToolOutcome, McpCallError>,
        call: Call<'_>,
    ) -> Result<CallToolOutcome, McpCallError> {
        let first = match first {
            Ok(CallToolOutcome::Task(task)) => return Ok(CallToolOutcome::Task(task)),
            Ok(CallToolOutcome::Complete(result)) => Ok(result),
            Err(error) => Err(error),
        };
        self.finish_payment_flow(params, first, call)
            .await
            .map(CallToolOutcome::Complete)
    }

    pub(crate) async fn call_tool(
        &self,
        params: CallToolParams,
        attempt: Attempt<'_>,
    ) -> Result<CallToolResult, McpCallError> {
        let call = attempt.call;
        let request = self
            .session
            .tool_result_with_origin(&params, attempt.observed());
        let first = attempt
            .send(&self.session, params.arguments.as_ref(), request)
            .await;
        self.finish_payment_flow(params, first, call).await
    }

    async fn finish_payment_flow(
        &self,
        params: CallToolParams,
        first: Result<CallToolResult, McpCallError>,
        call: Call<'_>,
    ) -> Result<CallToolResult, McpCallError> {
        let Some(payment) = &self.payment else {
            return first;
        };
        let required = match &first {
            Err(McpCallError::Session(SessionError::Rpc(error)))
                if error.code == MCP_PAYMENT_REQUIRED_CODE
                    && !matches!(error.status(), Some(500..=599)) =>
            {
                error.data.as_ref()
            }
            Ok(result) => payment_required_result(result),
            _ => None,
        };
        let Some(required) = required else {
            return first;
        };
        let management = ToolManagement {
            session: &self.session,
            params: params.clone(),
            call,
        };
        let Some(mut pending) = call
            .timed(payment.prepare_with_management(required, &management))
            .await?
            .map_err(McpCallError::Payment)?
        else {
            return first;
        };
        let mut paid = params;
        paid.insert_meta(MCP_CREDENTIAL_META_KEY, pending.credential().clone());
        let attempt = match call.begin(&paid.name).await {
            Ok(attempt) => attempt,
            Err(error) => {
                pending.rollback().await.map_err(McpCallError::Payment)?;
                return Err(McpCallError::Payment(error));
            }
        };
        let request = self
            .session
            .tool_result_with_origin(&paid, attempt.observed());
        let result = attempt
            .send(&self.session, paid.arguments.as_ref(), request)
            .await;
        let settle = match &result {
            Ok(result) if payment_required_result(result).is_some() => pending.rollback(),
            Ok(result) => match result
                .meta
                .as_ref()
                .and_then(|meta| meta.get(MCP_RECEIPT_META_KEY))
            {
                Some(receipt) => {
                    pending.receipt(receipt);
                    pending.commit()
                }
                None if result.is_error() => pending.rollback(),
                None => pending.commit(),
            },
            Err(McpCallError::Session(SessionError::Rpc(error)))
                if !matches!(error.status(), Some(500..=599)) =>
            {
                pending.rollback()
            }
            Err(_) => return result,
        };
        call.timed(settle).await?.map_err(McpCallError::Payment)?;
        result
    }

    async fn list_all_tools(
        &self,
        listing: ToolListing,
    ) -> Result<(u32, Vec<Tool>), McpServerError> {
        collect_paginated(
            "tools/list",
            listing.timeout(),
            || self.session.tools_revision(),
            |cursor| async move {
                let page = self.session.list_tools(cursor.clone()).await;
                let page = match page {
                    Err(SessionError::Transport(error))
                        if matches!(listing, ToolListing::Refresh(_))
                            && error.is_unsent()
                            && !self.session.is_closed() =>
                    {
                        self.session.list_tools(cursor).await
                    }
                    other => other,
                };
                let result = page.map_err(|error| McpServerError {
                    message: error_chain(&error),
                    refused: is_refusal(&error),
                })?;
                Ok((result.tools, result.next_cursor))
            },
        )
        .await
    }

    pub(crate) async fn native_tools(&self) -> Result<Vec<Tool>, String> {
        if !self.session.supports_tools() {
            return Ok(Vec::new());
        }
        self.refresh_oauth().await?;
        self.list_all_tools(ToolListing::Native)
            .await
            .map(|(_, tools)| tools)
            .map_err(|error| error.message)
    }

    pub(crate) fn supports_resources(&self) -> bool {
        self.session.supports_resources()
    }

    pub(crate) async fn list_resources(&self) -> Result<Value, String> {
        self.refresh_oauth().await?;
        let (_, resources) = collect_paginated(
            "resources/list",
            DEFAULT_MCP_PAGINATION_TIMEOUT,
            || (),
            |cursor| async move {
                let result = self
                    .session
                    .list_resources(cursor)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok::<_, String>((result.resources, result.next_cursor))
            },
        )
        .await?;
        let (_, templates) = collect_paginated(
            "resources/templates/list",
            DEFAULT_MCP_PAGINATION_TIMEOUT,
            || (),
            |cursor| async move {
                let result = self
                    .session
                    .list_resource_templates(cursor)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok::<_, String>((result.resource_templates, result.next_cursor))
            },
        )
        .await?;
        Ok(serde_json::json!({"resources": resources, "resourceTemplates": templates}))
    }

    pub(crate) async fn read_resource(&self, uri: &str) -> Result<Value, String> {
        self.refresh_oauth().await?;
        let result = self
            .session
            .read_resource(uri)
            .await
            .map_err(|e| e.to_string())?;
        serde_json::to_value(result).map_err(|e| e.to_string())
    }

    pub(crate) async fn refresh_oauth(&self) -> Result<(), String> {
        if let Some(oauth) = &self.oauth {
            oauth.refresh_if_needed().await?;
        }
        Ok(())
    }
}

fn payment_required_result(result: &CallToolResult) -> Option<&Value> {
    result.meta.as_ref()?.get(MCP_PAYMENT_REQUIRED_META_KEY)
}

struct ToolManagement<'a> {
    call: Call<'a>,
    session: &'a Session,
    params: CallToolParams,
}

impl McpPaymentManagement for ToolManagement<'_> {
    fn send<'life0, 'async_trait>(
        &'life0 self,
        credential: Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Option<Value>, String>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let output: Result<Option<Value>, String> = {
                let mut params = self.params.clone();
                params.insert_meta(MCP_CREDENTIAL_META_KEY, credential);
                let attempt = self.call.start(&params.name).await?;
                let reply = self
                    .session
                    .tool_result_with_origin(&params, attempt.observed())
                    .await;
                let result = attempt
                    .complete(self.session, params.arguments.as_ref(), reply)
                    .await
                    .map_err(|error| error.to_string())?;
                if payment_required_result(&result).is_some() {
                    return Err(
                        "the MCP server rejected the payment management credential".to_owned()
                    );
                }
                Ok(result
                    .meta
                    .as_ref()
                    .and_then(|meta| meta.get(MCP_RECEIPT_META_KEY))
                    .cloned())
            };
            output
        })
    }
}

pub(crate) struct ConnectedServer {
    pub revision: u32,
    pub client: Client,
    pub tools: Vec<Tool>,
}

#[cfg(not(target_family = "wasm"))]
struct HttpConnect<'a> {
    server_name: &'a str,
    server: &'a McpServer,
    url: &'a str,
    bearer: Option<&'a SecretSource>,
    source: Option<Arc<dyn BearerSource>>,
    headers: &'a std::collections::BTreeMap<String, SecretSource>,
    oauth_store: Option<Arc<dyn McpOAuthStore>>,
    oauth_metadata: Arc<OAuthMetadataCache>,
    parent: &'a Span,
}

#[cfg(not(target_family = "wasm"))]
struct StoredOAuthConnect<'a> {
    server_name: &'a str,
    server: &'a McpServer,
    url: &'a str,
    http_client: nanocode_http::Client,
    store: Arc<dyn McpOAuthStore>,
    metadata: Arc<OAuthMetadataCache>,
    parent: &'a Span,
}

async fn connect_embedded(
    server_name: &str,
    server: &McpServer,
    transport: &dyn McpEmbeddedTransport,
    parent: &Span,
) -> Result<ConnectedServer, McpServerError> {
    let session = Connection::open(server_name, transport)?;
    let session = connect_session(server, session, parent).await?;
    finish_startup(server, session, None, parent).await
}

#[cfg(target_family = "wasm")]
pub(crate) async fn connect(
    server_name: &str,
    server: &McpServer,
    sender: Option<&Arc<dyn nanocode_http::layer::Sender>>,
    parent: &Span,
) -> Result<ConnectedServer, McpServerError> {
    let (url, bearer, source, headers) = match &server.transport {
        McpTransport::Embedded(transport) => {
            return connect_embedded(server_name, server, transport.as_ref(), parent).await;
        }
        McpTransport::Stdio { .. } => {
            return Err(format!(
                "MCP server `{server_name}` uses stdio, which needs a native target"
            )
            .into());
        }
        McpTransport::StreamableHttp {
            url,
            bearer,
            source,
            headers,
        } => (url, bearer, source, headers),
    };
    let sender = sender.ok_or_else(|| {
        format!("MCP server `{server_name}` needs an HTTP sender (McpBuilder::http_sender)")
    })?;
    if url.trim().is_empty() {
        return Err("Streamable HTTP URL must not be empty".to_owned().into());
    }
    let headers = resolve_http_headers(headers)?;
    streamable_http::validate_custom_headers(headers.keys())?;
    let auth = match (bearer, source) {
        (Some(bearer), _) => {
            let token = bearer.resolve()?;
            if token.trim().is_empty() {
                return Err("resolved bearer token must not be empty".to_owned().into());
            }
            HttpAuth::Bearer(token)
        }
        (None, Some(source)) => HttpAuth::Source(source.connect().await?),
        (None, None) => HttpAuth::None,
    };
    let (session, outgoing, inbound) = server.session();
    streamable_http::spawn_with_sender_options(
        url.clone(),
        Arc::clone(sender),
        headers,
        auth,
        server.http,
        outgoing,
        inbound,
    );
    let session = connect_session(server, session, parent).await?;
    finish_startup(server, session, None, parent).await
}

#[cfg(not(target_family = "wasm"))]
pub(crate) async fn connect(
    server_name: &str,
    server: &McpServer,
    session: Option<&crate::SessionEnvironment>,
    oauth_store: Option<Arc<dyn McpOAuthStore>>,
    oauth_metadata: Arc<OAuthMetadataCache>,
    parent: &Span,
) -> Result<ConnectedServer, McpServerError> {
    let (transport_name, auth_mode) = match &server.transport {
        McpTransport::Embedded(_) => ("embedded", "none"),
        McpTransport::Stdio { .. } => ("stdio", "none"),
        McpTransport::StreamableHttp { bearer, .. } if bearer.is_some() => {
            ("streamable_http", "bearer")
        }
        McpTransport::StreamableHttp { source, .. } if source.is_some() => {
            ("streamable_http", "bearer_source")
        }
        McpTransport::StreamableHttp { .. } if oauth_store.is_some() => {
            ("streamable_http", "oauth_store")
        }
        McpTransport::StreamableHttp { .. } => ("streamable_http", "none"),
    };
    let span = info_span!(
        target: "nanocode_code_mode",
        parent: parent,
        "mcp.transport_connect",
        otel.kind = "client",
        otel.status_code = nanocode_trace::field::Empty,
        mcp.server = server_name,
        mcp.transport = transport_name,
        mcp.auth = auth_mode,
        status = nanocode_trace::field::Empty,
    );

    let result = match &server.transport {
        McpTransport::Embedded(transport) => {
            connect_embedded(server_name, server, transport.as_ref(), &span).await
        }
        McpTransport::Stdio {
            command,
            args,
            env,
            cwd,
        } => {
            if command.trim().is_empty() {
                return Err("stdio command must not be empty".to_owned().into());
            }
            let mut command = nanocode_executor::process::Command::new(command);
            command.args(args);
            let stderr = match server.environment {
                StdioEnvironment::Inherited => {
                    command.envs(env);
                    crate::SessionEnvironment::apply_or_clear(session, command.as_std_mut());
                    Stdio::piped()
                }
                StdioEnvironment::Cleared => {
                    command.env_clear();
                    for name in CLEARED_ENVIRONMENT_KEPT {
                        if let Some(value) = std::env::var_os(name) {
                            command.env(name, value);
                        }
                    }
                    command.envs(env);
                    Stdio::null()
                }
            };
            if let Some(cwd) = cwd {
                command.current_dir(cwd);
            }
            let (session, outgoing, inbound) = server.session();
            let stderr = stdio::spawn(command, outgoing, inbound, stderr)
                .map_err(|error| format!("failed to launch stdio transport: {error}"))?;
            if let Some(stderr) = stderr {
                drain_server_stderr(server_name.to_owned(), stderr);
            }
            let session = connect_session(server, session, &span).await?;
            finish_startup(server, session, None, &span).await
        }
        McpTransport::StreamableHttp {
            url,
            bearer,
            source,
            headers,
        } => {
            connect_http(HttpConnect {
                server_name,
                server,
                url,
                bearer: bearer.as_ref(),
                source: source.clone(),
                headers,
                oauth_store,
                oauth_metadata,
                parent: &span,
            })
            .await
        }
    };
    span.record(
        "status",
        if result.is_ok() {
            "completed"
        } else {
            "failed"
        },
    );
    span.record(
        "otel.status_code",
        if result.is_ok() { "OK" } else { "ERROR" },
    );
    result
}

#[cfg(not(target_family = "wasm"))]
async fn connect_http(input: HttpConnect<'_>) -> Result<ConnectedServer, McpServerError> {
    let HttpConnect {
        server_name,
        server,
        url,
        bearer,
        source,
        headers,
        oauth_store,
        oauth_metadata,
        parent,
    } = input;
    if url.trim().is_empty() {
        return Err("Streamable HTTP URL must not be empty".to_owned().into());
    }
    let default_headers = resolve_http_headers(headers)?;
    streamable_http::validate_custom_headers(default_headers.keys())?;
    let replays_plaintext_proxy_credentials = default_headers.contains_key(PROXY_AUTHORIZATION);
    nanocode_tls::install_default_rustls_crypto_provider();
    let mut http_client = nanocode_http::Client::builder();
    if !server.http.reuse_connections {
        http_client = http_client.pool_max_idle_per_host(0);
    }
    let http_client = http_client
        .redirect(nanocode_mcp_http::same_origin_redirect_policy(
            replays_plaintext_proxy_credentials,
        ))
        .default_headers(nanocode_http::accept_encoding(default_headers))
        .build()
        .map_err(|error| format!("failed to build MCP HTTP client: {error}"))?;
    if let Some(bearer) = bearer {
        let token = bearer.resolve()?;
        if token.trim().is_empty() {
            return Err("resolved bearer token must not be empty".to_owned().into());
        }
        let session =
            connect_http_session(server, url, http_client, HttpAuth::Bearer(token), parent).await?;
        return finish_startup(server, session, None, parent).await;
    }
    if let Some(source) = source {
        let auth = HttpAuth::Source(source.connect().await?);
        let session = connect_http_session(server, url, http_client, auth, parent).await?;
        return finish_startup(server, session, None, parent).await;
    }
    if let Some(store) = oauth_store {
        return connect_stored_oauth(StoredOAuthConnect {
            server_name,
            server,
            url,
            http_client,
            store,
            metadata: oauth_metadata,
            parent,
        })
        .await;
    }
    let session = connect_http_session(server, url, http_client, HttpAuth::None, parent).await?;
    finish_startup(server, session, None, parent).await
}

#[cfg(not(target_family = "wasm"))]
async fn connect_http_session(
    server: &McpServer,
    url: &str,
    http_client: nanocode_http::Client,
    auth: HttpAuth,
    parent: &Span,
) -> Result<Session, McpServerError> {
    let (session, outgoing, inbound) = server.session();
    streamable_http::spawn_with_options(
        url.to_owned(),
        http_client,
        auth,
        server.http,
        outgoing,
        inbound,
    );
    connect_session(server, session, parent).await
}

fn resolve_http_headers(
    headers: &std::collections::BTreeMap<String, SecretSource>,
) -> Result<HeaderMap, String> {
    let mut default_headers = HeaderMap::with_capacity(headers.len().saturating_add(1));
    default_headers.insert(USER_AGENT, HeaderValue::from_static(MCP_USER_AGENT));
    for (name, source) in headers {
        let name = name
            .parse::<HeaderName>()
            .map_err(|error| format!("invalid HTTP header name `{name}`: {error}"))?;
        let value = source.resolve()?;
        let mut value = HeaderValue::from_str(&value)
            .map_err(|error| format!("invalid value for HTTP header `{name}`: {error}"))?;
        value.set_sensitive(true);
        default_headers.insert(name, value);
    }
    Ok(default_headers)
}

#[cfg(not(target_family = "wasm"))]
async fn connect_stored_oauth(
    input: StoredOAuthConnect<'_>,
) -> Result<ConnectedServer, McpServerError> {
    let StoredOAuthConnect {
        server_name,
        server,
        url,
        http_client,
        store,
        metadata,
        parent,
    } = input;
    let load_span = info_span!(
        target: "nanocode_code_mode",
        parent: parent,
        "mcp.oauth.credentials_load",
        otel.kind = "internal",
        otel.status_code = nanocode_trace::field::Empty,
        status = nanocode_trace::field::Empty,
        credential.found = nanocode_trace::field::Empty,
    );
    let credentials = store
        .load(server_name, url)
        .instrument(load_span.clone())
        .await;
    load_span.record(
        "status",
        if credentials.is_ok() {
            "completed"
        } else {
            "failed"
        },
    );
    load_span.record(
        "otel.status_code",
        if credentials.is_ok() { "OK" } else { "ERROR" },
    );
    if let Ok(credentials) = &credentials {
        load_span.record("credential.found", credentials.is_some());
    }
    let Some(credentials) = credentials? else {
        let session =
            connect_http_session(server, url, http_client, HttpAuth::None, parent).await?;
        return finish_startup(server, session, None, parent).await;
    };

    let restore_span = info_span!(
        target: "nanocode_code_mode",
        parent: parent,
        "mcp.oauth.restore",
        otel.kind = "internal",
        otel.status_code = nanocode_trace::field::Empty,
        status = nanocode_trace::field::Empty,
        metadata.cache_hit = nanocode_trace::field::Empty,
    );
    let oauth = transport_from_credentials(
        server_name,
        url,
        http_client.clone(),
        store,
        credentials,
        &metadata,
    )
    .instrument(restore_span.clone())
    .await;
    restore_span.record("status", if oauth.is_ok() { "completed" } else { "failed" });
    restore_span.record(
        "otel.status_code",
        if oauth.is_ok() { "OK" } else { "ERROR" },
    );
    if let Ok(oauth) = &oauth {
        restore_span.record("metadata.cache_hit", oauth.metadata_cache_hit);
    }
    let oauth = oauth?;
    let runtime = oauth.runtime;
    runtime.refresh_if_needed().await?;
    let session = connect_http_session(
        server,
        url,
        http_client,
        HttpAuth::OAuth(Arc::clone(&runtime)),
        parent,
    )
    .await?;
    finish_startup(server, session, Some(runtime), parent).await
}

async fn connect_session(
    server: &McpServer,
    session: Session,
    parent: &Span,
) -> Result<Session, McpServerError> {
    let span = info_span!(
        target: "nanocode_code_mode",
        parent: parent,
        "mcp.initialize",
        otel.kind = "client",
        otel.status_code = nanocode_trace::field::Empty,
        status = nanocode_trace::field::Empty,
    );

    let client_info = Implementation::new(MCP_CLIENT_NAME, env!("CARGO_PKG_VERSION"));
    let probe = if server.events {
        match nanocode_platform::timeout(
            server.startup_timeout,
            session.discover(client_info.clone()),
        )
        .await
        {
            Ok(Ok(None)) => None,
            Ok(result) => Some(result),
            Err(_) if matches!(server.transport, McpTransport::Stdio { .. }) => None,
            Err(_) => {
                return Err(operation_timeout(server.startup_timeout, "server/discover").into());
            }
        }
    } else {
        None
    };
    let (method, handshake) = match probe {
        Some(result) => ("server/discover", result),
        None => (
            "initialize",
            nanocode_platform::timeout(server.startup_timeout, session.initialize(client_info))
                .await
                .map_err(|_| operation_timeout(server.startup_timeout, "initialize"))?
                .map(Some),
        ),
    };
    let result = match handshake {
        Ok(_) => Ok(session),
        Err(error) => Err(McpServerError {
            message: format!(
                "MCP {method} failed: {}",
                session
                    .close_cause()
                    .map_or_else(|| error_chain(&error), str::to_owned)
            ),
            refused: is_refusal(&error),
        }),
    };
    span.record(
        "status",
        if result.is_ok() {
            "completed"
        } else {
            "failed"
        },
    );
    span.record(
        "otel.status_code",
        if result.is_ok() { "OK" } else { "ERROR" },
    );
    result
}

#[cfg(not(target_family = "wasm"))]
fn drain_server_stderr(server_name: String, stderr: nanocode_executor::process::ChildStderr) {
    drop(nanocode_platform::spawn_task(async move {
        let mut stderr = stderr;
        let mut chunk = [0_u8; MCP_STDERR_CHUNK_BYTES];
        let mut chunk_index = 0_u64;
        loop {
            match stderr.read(&mut chunk).await {
                Ok(0) => break,
                Ok(size) => {
                    let content = &chunk[..size];
                    if let Ok(message) = std::str::from_utf8(content) {
                        nanocode_trace::info!(
                            target: "nanocode_code_mode",
                            server = %server_name,
                            chunk.index = chunk_index,
                            chunk.bytes = size,
                            message,
                            "MCP server stderr"
                        );
                    } else {
                        nanocode_trace::info!(
                            target: "nanocode_code_mode",
                            server = %server_name,
                            chunk.index = chunk_index,
                            chunk.bytes = size,
                            message.bytes = ?content,
                            "MCP server stderr"
                        );
                    }
                    chunk_index = chunk_index.saturating_add(1);
                }
                Err(error) => {
                    nanocode_trace::warn!(
                        target: "nanocode_code_mode",
                        server = %server_name,
                        %error,
                        "failed to read MCP server stderr"
                    );
                    break;
                }
            }
        }
    }));
}

async fn finish_startup(
    server: &McpServer,
    session: Session,
    oauth: Option<Arc<OAuthRuntime>>,
    parent: &Span,
) -> Result<ConnectedServer, McpServerError> {
    let client = Arc::new(ClientInner {
        session,
        oauth,
        observer: server.call_observer.clone(),
        payment: server.payment.clone(),
        task_inline_wait: server.task_inline_wait,
        event_sink: server.event_sink.clone(),
        state_store: server.state_store.clone(),
    });
    list_tools(
        server,
        client,
        parent,
        ToolListing::Startup(server.startup_timeout),
    )
    .await
}

#[derive(Clone, Copy)]
pub(super) enum ToolListing {
    Native,
    Startup(std::time::Duration),
    Refresh(std::time::Duration),
}

impl ToolListing {
    pub(super) fn timeout(self) -> std::time::Duration {
        match self {
            Self::Native => DEFAULT_MCP_PAGINATION_TIMEOUT,
            Self::Startup(limit) => limit.min(DEFAULT_MCP_PAGINATION_TIMEOUT),
            Self::Refresh(limit) => limit,
        }
    }
}

pub(super) async fn list_tools(
    server: &McpServer,
    client: Client,
    parent: &Span,
    listing: ToolListing,
) -> Result<ConnectedServer, McpServerError> {
    let span = info_span!(
        target: "nanocode_code_mode",
        parent: parent,
        "mcp.tools_list",
        otel.kind = "client",
        otel.status_code = nanocode_trace::field::Empty,
        status = nanocode_trace::field::Empty,
        tool.count = nanocode_trace::field::Empty,
    );
    client.refresh_oauth().await?;
    let tools = if !client.session.supports_tools() {
        Ok((client.session.tools_revision(), Vec::new()))
    } else {
        client
            .list_all_tools(listing)
            .instrument(span.clone())
            .await
            .map_err(|error| McpServerError {
                message: format!(
                    "MCP tools/list failed: {}",
                    client
                        .session
                        .close_cause()
                        .map_or(error.message, str::to_owned)
                ),
                refused: error.refused,
            })
    };
    span.record("status", if tools.is_ok() { "completed" } else { "failed" });
    span.record(
        "otel.status_code",
        if tools.is_ok() { "OK" } else { "ERROR" },
    );
    if let Ok((_, tools)) = &tools {
        span.record(
            "tool.count",
            tools
                .iter()
                .filter(|tool| server.includes_tool(&tool.name))
                .count(),
        );
    }
    let (revision, tools) = tools?;
    Ok(ConnectedServer {
        client,
        tools,
        revision,
    })
}

fn is_refusal(error: &SessionError) -> bool {
    let refusal = |status: u16| status != 401 && (400..500).contains(&status);
    match error {
        SessionError::Rpc(error) => error.status().is_none_or(refusal),
        SessionError::Transport(error) => error.status().is_some_and(refusal),
        _ => false,
    }
}

fn operation_timeout(timeout: std::time::Duration, operation: &str) -> String {
    format!(
        "MCP {operation} exceeded {:.1} seconds",
        timeout.as_secs_f64()
    )
}
