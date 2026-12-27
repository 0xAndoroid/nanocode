use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const JSONRPC_VERSION: &str = "2.0";
pub const SUPPORTED_PROTOCOL_VERSION: u32 = 1;
pub const AGENT_NAME: &str = "nanocode";

pub const PARSE_ERROR: i32 = -32700;
pub const INVALID_REQUEST: i32 = -32600;
pub const METHOD_NOT_FOUND: i32 = -32601;
pub const INVALID_PARAMS: i32 = -32602;
pub const INTERNAL_ERROR: i32 = -32603;
pub const REQUEST_CANCELLED: i32 = -32800;
pub const AUTH_REQUIRED: i32 = -32000;
pub const RESOURCE_NOT_FOUND: i32 = -32002;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    Number(i64),
    String(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl RpcError {
    #[must_use]
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    #[must_use]
    pub fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }

    #[must_use]
    pub fn parse(message: impl Into<String>) -> Self {
        Self::new(PARSE_ERROR, message)
    }

    #[must_use]
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(INVALID_REQUEST, message)
    }

    #[must_use]
    pub fn method_not_found(method: &str) -> Self {
        Self::new(METHOD_NOT_FOUND, format!("method not found: {method}"))
    }

    #[must_use]
    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(INVALID_PARAMS, message)
    }

    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(INTERNAL_ERROR, message)
    }

    #[must_use]
    pub fn session_not_found(session_id: &str) -> Self {
        let code = if crate::sim::mutated(crate::sim::Mutation::AcpDropsUnknownSessionCode) {
            INTERNAL_ERROR
        } else {
            RESOURCE_NOT_FOUND
        };
        Self::new(code, format!("session not found: {session_id}"))
            .with_data(serde_json::json!({ "sessionId": session_id }))
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RpcResponse {
    pub jsonrpc: &'static str,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl RpcResponse {
    #[must_use]
    pub fn ok(id: &RequestId, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            id: serde_json::to_value(id).unwrap_or(Value::Null),
            result: Some(result),
            error: None,
        }
    }

    #[must_use]
    pub fn err(id: Option<&RequestId>, error: RpcError) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            id: id
                .and_then(|value| serde_json::to_value(value).ok())
                .unwrap_or(Value::Null),
            result: None,
            error: Some(error),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RpcNotification {
    pub jsonrpc: &'static str,
    pub method: &'static str,
    pub params: Value,
}

impl RpcNotification {
    #[must_use]
    pub const fn new(method: &'static str, params: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            method,
            params,
        }
    }
}

#[derive(Debug)]
pub enum InboundMessage {
    Request {
        id: RequestId,
        method: String,
        params: Value,
    },
    Notification {
        method: String,
        params: Value,
    },
    Invalid {
        id: Option<RequestId>,
        error: RpcError,
    },
}

#[must_use]
pub fn parse_inbound(line: &str) -> InboundMessage {
    let parsed: Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(error) => {
            return InboundMessage::Invalid {
                id: None,
                error: RpcError::parse(format!("invalid JSON: {error}")),
            };
        }
    };
    let Some(object) = parsed.as_object() else {
        return InboundMessage::Invalid {
            id: None,
            error: RpcError::invalid_request("JSON-RPC message must be an object"),
        };
    };
    let id = match object.get("id") {
        None => None,
        Some(value) => match parse_request_id(value) {
            Ok(id) => Some(id),
            Err(error) => return InboundMessage::Invalid { id: None, error },
        },
    };
    if object.get("jsonrpc").and_then(Value::as_str) != Some(JSONRPC_VERSION) {
        return InboundMessage::Invalid {
            id,
            error: RpcError::invalid_request("jsonrpc must be \"2.0\""),
        };
    }
    let Some(method) = object.get("method").and_then(Value::as_str) else {
        return InboundMessage::Invalid {
            id,
            error: RpcError::invalid_request("missing string method field"),
        };
    };
    let params = object
        .get("params")
        .cloned()
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    match id {
        Some(id) => InboundMessage::Request {
            id,
            method: method.to_owned(),
            params,
        },
        None => InboundMessage::Notification {
            method: method.to_owned(),
            params,
        },
    }
}

fn parse_request_id(value: &Value) -> Result<RequestId, RpcError> {
    match value {
        Value::Number(number) => number.as_i64().map(RequestId::Number).ok_or_else(|| {
            RpcError::invalid_request("request id must be a 64-bit integer or string")
        }),
        Value::String(text) => Ok(RequestId::String(text.clone())),
        _ => Err(RpcError::invalid_request(
            "request id must be an integer or string",
        )),
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClientCapabilities {
    #[serde(default)]
    pub fs: Option<Value>,
    #[serde(default)]
    pub terminal: Option<bool>,
    #[serde(default)]
    pub session: Option<Value>,
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

impl ClientCapabilities {
    #[must_use]
    pub fn supports_terminal_output(&self) -> bool {
        self.meta
            .as_ref()
            .and_then(|meta| meta.get("terminal_output"))
            .and_then(Value::as_bool)
            == Some(true)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeParams {
    pub protocol_version: u32,
    #[serde(default)]
    pub client_capabilities: ClientCapabilities,
    #[serde(default)]
    pub client_info: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentInfo {
    pub name: String,
    pub title: String,
    pub version: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptCapabilities {
    pub image: bool,
    pub audio: bool,
    pub embedded_context: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpCapabilities {
    pub http: bool,
    pub sse: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmptyCapability {}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionCapabilities {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub list: Option<EmptyCapability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub close: Option<EmptyCapability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<EmptyCapability>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentCapabilities {
    pub load_session: bool,
    pub prompt_capabilities: PromptCapabilities,
    pub mcp_capabilities: McpCapabilities,
    pub session_capabilities: SessionCapabilities,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResult {
    pub protocol_version: u32,
    pub agent_capabilities: AgentCapabilities,
    pub agent_info: AgentInfo,
    pub auth_methods: Vec<Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EnvVariable {
    pub name: String,
    pub value: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HttpHeader {
    pub name: String,
    pub value: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum McpServerConfig {
    Stdio {
        name: String,
        command: String,
        args: Vec<String>,
        env: Vec<EnvVariable>,
    },
    Http {
        name: String,
        url: String,
        headers: Vec<HttpHeader>,
    },
    Sse {
        name: String,
        url: String,
        headers: Vec<HttpHeader>,
    },
}

impl McpServerConfig {
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Stdio { name, .. } | Self::Http { name, .. } | Self::Sse { name, .. } => name,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawMcpServer {
    #[serde(rename = "type")]
    kind: Option<String>,
    name: String,
    command: Option<String>,
    #[serde(default)]
    args: Option<Vec<String>>,
    #[serde(default)]
    env: Option<Vec<EnvVariable>>,
    url: Option<String>,
    #[serde(default)]
    headers: Option<Vec<HttpHeader>>,
}

pub fn parse_mcp_servers(raw: &[Value]) -> Result<Vec<McpServerConfig>, RpcError> {
    let mut parsed = Vec::with_capacity(raw.len());
    let mut names = BTreeSet::new();
    for entry in raw {
        let server: RawMcpServer = serde_json::from_value(entry.clone()).map_err(|error| {
            RpcError::invalid_params(format!("invalid mcpServers entry: {error}"))
        })?;
        if server.name.trim().is_empty() {
            return Err(RpcError::invalid_params(
                "mcpServers entry name must not be empty",
            ));
        }
        if !names.insert(server.name.clone()) {
            return Err(RpcError::invalid_params(format!(
                "duplicate MCP server name: {}",
                server.name
            )));
        }
        let kind = server.kind.as_deref().unwrap_or("stdio");
        match kind {
            "stdio" => {
                let command = server.command.ok_or_else(|| {
                    RpcError::invalid_params(format!(
                        "stdio MCP server {} requires command",
                        server.name
                    ))
                })?;
                if command.trim().is_empty() {
                    return Err(RpcError::invalid_params(format!(
                        "stdio MCP server {} command must not be empty",
                        server.name
                    )));
                }
                parsed.push(McpServerConfig::Stdio {
                    name: server.name,
                    command,
                    args: server.args.unwrap_or_default(),
                    env: server.env.unwrap_or_default(),
                });
            }
            "http" => {
                let url = server.url.ok_or_else(|| {
                    RpcError::invalid_params(format!(
                        "http MCP server {} requires url",
                        server.name
                    ))
                })?;
                if url.trim().is_empty() {
                    return Err(RpcError::invalid_params(format!(
                        "http MCP server {} url must not be empty",
                        server.name
                    )));
                }
                parsed.push(McpServerConfig::Http {
                    name: server.name,
                    url,
                    headers: server.headers.unwrap_or_default(),
                });
            }
            "sse" => {
                let url = server.url.unwrap_or_default();
                parsed.push(McpServerConfig::Sse {
                    name: server.name,
                    url,
                    headers: server.headers.unwrap_or_default(),
                });
            }
            other => {
                return Err(RpcError::invalid_params(format!(
                    "unsupported MCP server transport: {other}"
                )));
            }
        }
    }
    Ok(parsed)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConfigOptionValue {
    Select(String),
    Boolean(bool),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InitialConfigOption {
    pub config_id: String,
    pub value: ConfigOptionValue,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawInitialConfigOption {
    config_id: String,
    #[serde(rename = "type")]
    kind: Option<String>,
    value: Value,
}

pub fn parse_initial_config_options(
    raw: Option<&[Value]>,
) -> Result<Vec<InitialConfigOption>, RpcError> {
    let Some(entries) = raw else {
        return Ok(Vec::new());
    };
    let mut parsed = Vec::with_capacity(entries.len());
    let mut seen = BTreeSet::new();
    for entry in entries {
        let item: RawInitialConfigOption =
            serde_json::from_value(entry.clone()).map_err(|error| {
                RpcError::invalid_params(format!("invalid configOptions entry: {error}"))
            })?;
        if item.config_id.trim().is_empty() {
            return Err(RpcError::invalid_params("configId must not be empty"));
        }
        if !seen.insert(item.config_id.clone()) {
            return Err(RpcError::invalid_params(format!(
                "duplicate configId in configOptions: {}",
                item.config_id
            )));
        }
        let value = parse_config_value(item.kind.as_deref(), &item.value)?;
        parsed.push(InitialConfigOption {
            config_id: item.config_id,
            value,
        });
    }
    Ok(parsed)
}

pub fn parse_config_value(
    kind: Option<&str>,
    value: &Value,
) -> Result<ConfigOptionValue, RpcError> {
    match kind {
        Some("boolean") => value
            .as_bool()
            .map(ConfigOptionValue::Boolean)
            .ok_or_else(|| {
                RpcError::invalid_params("boolean config option requires boolean value")
            }),
        _ => value
            .as_str()
            .map(|text| ConfigOptionValue::Select(text.to_owned()))
            .ok_or_else(|| RpcError::invalid_params("select config option requires string value")),
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NewSessionParams {
    pub cwd: String,
    #[serde(default)]
    pub mcp_servers: Vec<Value>,
    #[serde(default)]
    pub config_options: Option<Vec<Value>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NewSessionResult {
    pub session_id: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub config_options: Vec<ConfigOption>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadSessionParams {
    pub session_id: String,
    pub cwd: String,
    #[serde(default)]
    pub mcp_servers: Vec<Value>,
    #[serde(default)]
    pub config_options: Option<Vec<Value>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadSessionResult {
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub config_options: Vec<ConfigOption>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListSessionsParams {
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub cursor: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionInfo {
    pub session_id: String,
    pub cwd: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListSessionsResult {
    pub sessions: Vec<SessionInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionCloseParams {
    pub session_id: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionOptionsParams {
    pub cwd: String,
    #[serde(default)]
    pub session_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionOptionsResult {
    pub config_options: Vec<ConfigOption>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetConfigOptionParams {
    pub session_id: String,
    pub config_id: String,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    pub value: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetConfigOptionResult {
    pub config_options: Vec<ConfigOption>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SelectOption {
    pub value: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ConfigOption {
    pub id: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
    pub current_value: String,
    pub options: Vec<SelectOption>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptParams {
    pub session_id: String,
    pub prompt: Vec<ContentBlock>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionCancelParams {
    pub session_id: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CancelRequestParams {
    pub request_id: RequestId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    MaxTurnRequests,
    Refusal,
    Cancelled,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptResponse {
    pub stop_reason: StopReason,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Image {
        data: String,
        #[serde(rename = "mimeType")]
        mime_type: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        uri: Option<String>,
    },
    Audio {
        data: String,
        #[serde(rename = "mimeType")]
        mime_type: String,
    },
    Resource {
        resource: EmbeddedResource,
    },
    ResourceLink {
        uri: String,
        name: String,
        #[serde(rename = "mimeType", skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddedResource {
    pub uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(flatten)]
    pub body: EmbeddedResourceBody,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddedResourceBody {
    Text { text: String },
    Blob { blob: String },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    Read,
    Edit,
    Delete,
    Move,
    Search,
    Execute,
    Think,
    Fetch,
    SwitchMode,
    Other,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallStatus {
    Pending,
    InProgress,
    Completed,
    Failed,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallLocation {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolCallContent {
    Content {
        content: ContentBlock,
    },
    Diff {
        path: String,
        #[serde(rename = "oldText")]
        old_text: Option<String>,
        #[serde(rename = "newText")]
        new_text: String,
    },
    Terminal {
        #[serde(rename = "terminalId")]
        terminal_id: String,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallUpdate {
    pub tool_call_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<ToolKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<ToolCallStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<ToolCallContent>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locations: Option<Vec<ToolCallLocation>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_input: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_output: Option<Value>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Cost {
    pub amount: f64,
    pub currency: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageUpdate {
    pub used: u64,
    pub size: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<Cost>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "sessionUpdate", rename_all = "snake_case")]
pub enum SessionUpdate {
    UserMessageChunk {
        content: ContentBlock,
    },
    AgentMessageChunk {
        content: ContentBlock,
    },
    AgentThoughtChunk {
        content: ContentBlock,
    },
    ToolCall {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        title: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        kind: ToolKind,
        status: ToolCallStatus,
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<Vec<ToolCallContent>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        locations: Option<Vec<ToolCallLocation>>,
        #[serde(rename = "rawInput", skip_serializing_if = "Option::is_none")]
        raw_input: Option<Value>,
        #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
        meta: Option<Value>,
    },
    ToolCallUpdate {
        #[serde(flatten)]
        update: ToolCallUpdate,
    },
    UsageUpdate {
        #[serde(flatten)]
        usage: UsageUpdate,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionUpdateNotification {
    pub session_id: String,
    pub update: SessionUpdate,
}
