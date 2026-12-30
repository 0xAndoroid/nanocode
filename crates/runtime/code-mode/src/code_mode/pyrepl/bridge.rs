use crate::{
    CodeModeToolset, MCP_DISPATCH_TOOL, ToolContext, ToolOutputBody, ToolOutputContent,
    code_mode::CellGuard,
    code_mode_description::{image_reader, normalize_python_identifier, python_tool_alias},
    embedded::{
        CodeModeObserver, CodeModeUpdate, NestedToolCall, NestedToolRoute, OwnedToolContext,
    },
};
use nanocode_io::{
    AsyncBufReadExt as _, AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _, BufReader,
};
use nanocode_sync::{InOrder, StreamExt as _};
use nanocode_tool_contracts::ToolReceipt;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    ffi::OsString,
    io,
    sync::Arc,
    time::Duration,
};

const DISPATCHED: &[u8] = b"{\"dispatched\":true}\n";
const BRIDGE_TOKEN_BYTES: usize = 32;
const BRIDGE_TOKEN_LINE_LEN: usize = 2 * BRIDGE_TOKEN_BYTES + 1;

#[cfg(unix)]
use nanocode_sys::unix::UNIX_SUN_PATH_MAX;

#[cfg(unix)]
const BRIDGE_SOCKET_LEAF: &str = "sock";

#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

#[cfg(unix)]
struct OwnedBridgeDir {
    dir: std::path::PathBuf,
    dir_id: FileIdentity,
    socket: Option<(std::path::PathBuf, FileIdentity)>,
}

#[cfg(unix)]
impl Drop for OwnedBridgeDir {
    fn drop(&mut self) {
        use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _};
        let Ok(dir_meta) = std::fs::symlink_metadata(&self.dir) else {
            return;
        };
        if !dir_meta.file_type().is_dir()
            || dir_meta.dev() != self.dir_id.dev
            || dir_meta.ino() != self.dir_id.ino
        {
            return;
        }
        if let Some((socket, sock_id)) = &self.socket
            && let Ok(sock_meta) = std::fs::symlink_metadata(socket)
            && sock_meta.file_type().is_socket()
            && sock_meta.dev() == sock_id.dev
            && sock_meta.ino() == sock_id.ino
        {
            let _ = std::fs::remove_file(socket);
        }
        let _ = std::fs::remove_dir(&self.dir);
    }
}

#[cfg(unix)]
fn open_dir_nofollow(path: &std::path::Path) -> io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt as _;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(
            nanocode_sys::libc::O_DIRECTORY
                | nanocode_sys::libc::O_NOFOLLOW
                | nanocode_sys::libc::O_CLOEXEC,
        )
        .open(path)
        .map_err(|error| io::Error::new(error.kind(), format!("open {}: {error}", path.display())))
}

#[cfg(unix)]
fn verify_trusted_temp_root(root: &std::path::Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt as _;
    use std::path::Component;

    if !root.is_absolute()
        || root.parent().is_none()
        || root
            .components()
            .skip(1)
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("unsafe bridge temp root {}: not canonical", root.display()),
        ));
    }
    let ancestors: Vec<_> = root.ancestors().collect();
    for path in ancestors.into_iter().rev() {
        let meta = open_dir_nofollow(path)?.metadata().map_err(|error| {
            io::Error::new(error.kind(), format!("fstat {}: {error}", path.display()))
        })?;
        let mode = meta.mode() & 0o7777;
        let safe_mode = if path == root {
            mode == 0o1777
        } else {
            mode & 0o022 == 0
        };
        if !meta.is_dir() || meta.uid() != 0 || !safe_mode {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "unsafe bridge temp root {}: {} has uid {} mode {mode:#o}",
                    root.display(),
                    path.display(),
                    meta.uid()
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn trusted_short_temp_root() -> io::Result<std::path::PathBuf> {
    let root = std::fs::canonicalize("/tmp")
        .map_err(|error| io::Error::new(error.kind(), format!("canonicalize /tmp: {error}")))?;
    verify_trusted_temp_root(&root)?;
    Ok(root)
}

#[cfg(unix)]
fn create_owned_bridge_dir(root: &std::path::Path, euid: u32) -> io::Result<OwnedBridgeDir> {
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _};

    let mut bytes = [0; size_of::<u128>()];
    nanocode_platform::fill_random(&mut bytes).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "generate bridge directory name under {}: {error}",
                root.display()
            ),
        )
    })?;
    let dir = root.join(format!("nc-py-{:032x}", u128::from_ne_bytes(bytes)));
    let socket_path = dir.join(BRIDGE_SOCKET_LEAF);
    if socket_path.as_os_str().as_encoded_bytes().len() > UNIX_SUN_PATH_MAX {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "bridge socket path {} exceeds AF_UNIX limit ({UNIX_SUN_PATH_MAX} bytes)",
                socket_path.display()
            ),
        ));
    }
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&dir)
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("create bridge directory {}: {error}", dir.display()),
            )
        })?;
    let meta = match open_dir_nofollow(&dir).and_then(|file| {
        file.metadata().map_err(|error| {
            io::Error::new(error.kind(), format!("fstat {}: {error}", dir.display()))
        })
    }) {
        Ok(meta) => meta,
        Err(error) => {
            let _ = std::fs::remove_dir(&dir);
            return Err(error);
        }
    };
    let owned = OwnedBridgeDir {
        dir,
        dir_id: FileIdentity {
            dev: meta.dev(),
            ino: meta.ino(),
        },
        socket: None,
    };
    let mode = meta.mode() & 0o7777;
    if !meta.is_dir() || meta.uid() != euid || mode != 0o700 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "unsafe bridge directory {}: expected uid {euid} mode 0o700, got uid {} mode {mode:#o}",
                owned.dir.display(),
                meta.uid()
            ),
        ));
    }
    Ok(owned)
}

#[cfg(unix)]
pub(super) struct BridgeListener {
    listener: nanocode_executor::UnixListener,
    path: std::path::PathBuf,
    _owned: OwnedBridgeDir,
}

#[cfg(unix)]
impl BridgeListener {
    pub(super) fn bind() -> io::Result<Self> {
        let root = trusted_short_temp_root()?;
        let euid = nanocode_sys::unix::euid();
        let owned = create_owned_bridge_dir(&root, euid)?;
        Self::bind_owned(owned, euid)
    }

    fn bind_owned(mut owned: OwnedBridgeDir, euid: u32) -> io::Result<Self> {
        use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _, PermissionsExt as _};

        let path = owned.dir.join(BRIDGE_SOCKET_LEAF);
        let bound = nanocode_sys::unix::BoundUnixSocket::bind(&path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("bind bridge socket {}: {error}", path.display()),
            )
        })?;
        let bound_meta = std::fs::symlink_metadata(&path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("lstat bridge socket {}: {error}", path.display()),
            )
        })?;
        if !bound_meta.file_type().is_socket() || bound_meta.uid() != euid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "unsafe bridge socket {}: expected socket uid {euid}, got uid {}",
                    path.display(),
                    bound_meta.uid()
                ),
            ));
        }
        let sock_id = FileIdentity {
            dev: bound_meta.dev(),
            ino: bound_meta.ino(),
        };
        owned.socket = Some((path.clone(), sock_id));
        let std_listener = bound.listen().map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("listen bridge socket {}: {error}", path.display()),
            )
        })?;
        let listener =
            nanocode_executor::UnixListener::from_std(std_listener).map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("register bridge socket {}: {error}", path.display()),
                )
            })?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).map_err(
            |error| {
                io::Error::new(
                    error.kind(),
                    format!("chmod bridge socket {}: {error}", path.display()),
                )
            },
        )?;
        let meta = std::fs::symlink_metadata(&path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("lstat bridge socket {}: {error}", path.display()),
            )
        })?;
        let mode = meta.mode() & 0o7777;
        if !meta.file_type().is_socket()
            || meta.uid() != euid
            || mode != 0o600
            || meta.dev() != sock_id.dev
            || meta.ino() != sock_id.ino
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "unsafe bridge socket {}: expected socket uid {euid} mode 0o600, got uid {} mode {mode:#o}",
                    path.display(),
                    meta.uid()
                ),
            ));
        }
        Ok(Self {
            listener,
            path,
            _owned: owned,
        })
    }

    pub(super) fn env_vars(&self) -> (OsString, Option<OsString>) {
        (self.path.as_os_str().to_os_string(), None)
    }

    pub(super) const fn auth_token(&self) -> Option<&str> {
        None
    }

    pub(super) async fn accept(&self) -> io::Result<nanocode_executor::UnixStream> {
        self.listener
            .accept()
            .await
            .map(|(stream, _)| stream)
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("accept bridge socket {}: {error}", self.path.display()),
                )
            })
    }
}

#[cfg(windows)]
pub(super) type BridgeListener = TcpBridgeListener;

#[cfg(any(windows, test))]
pub(super) struct TcpBridgeListener {
    listener: nanocode_executor::TcpListener,
    addr: std::net::SocketAddr,
    token: String,
}

#[cfg(any(windows, test))]
impl TcpBridgeListener {
    pub(super) fn bind() -> io::Result<Self> {
        let std_listener =
            std::net::TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))?;
        let addr = std_listener.local_addr()?;
        let listener = nanocode_executor::TcpListener::from_std(std_listener)?;
        let token = generate_bridge_token()?;
        Ok(Self {
            listener,
            addr,
            token,
        })
    }

    pub(super) fn env_vars(&self) -> (OsString, Option<OsString>) {
        (
            OsString::from(format!("tcp://{}", self.addr)),
            Some(OsString::from(&self.token)),
        )
    }

    pub(super) fn auth_token(&self) -> Option<&str> {
        Some(&self.token)
    }

    pub(super) async fn accept(&self) -> io::Result<nanocode_executor::TcpStream> {
        loop {
            let (stream, peer) = self.listener.accept().await?;
            if !peer.ip().is_loopback() {
                continue;
            }
            let _ = stream.set_nodelay(true);
            return Ok(stream);
        }
    }
}

#[cfg(any(windows, test))]
fn generate_bridge_token() -> io::Result<String> {
    let mut raw = [0_u8; BRIDGE_TOKEN_BYTES];
    nanocode_platform::fill_random(&mut raw)?;
    let mut hex = String::with_capacity(raw.len() * 2);
    for byte in raw {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut diff = left.len() ^ right.len();
    for (&a, &b) in left.iter().zip(right.iter()) {
        diff |= usize::from(a ^ b);
    }
    diff == 0
}

pub(super) const BOOTSTRAP_PY: &str = r#"
class ToolCallError(RuntimeError):
    def __init__(self, tool, message, output=None, structured_result=None):
        super().__init__(message)
        self.tool = tool
        self.output = output
        self.structured_result = structured_result

def _not_dispatched(label):
    return ToolCallError(
        label,
        f"tools.{label} did not run: its python call ended first. To run calls in parallel, collect "
        "every future (future.result()) in the same python call that submits it.",
        structured_result={"outcome": "not_dispatched"},
    )

class _ImageURL(str):
    def __repr__(self):
        size = (len(self) - self.index(",") - 1) * 3 // 4 - self.count("=", -2)
        return f"[{self[5:self.index(';')]}, {size} bytes; str(value) gives the image URL]"

def _wrap_image_urls(reply):
    import re as _re
    image = _re.compile(r"data:image/[^;,\s]+(?:;[^,]*)?;base64,[a-z0-9+/]+={0,2}", _re.I)
    pending = [reply]
    while pending:
        obj = pending.pop()
        for key, value in (obj.items() if isinstance(obj, dict) else enumerate(obj)):
            if isinstance(value, (dict, list)):
                pending.append(value)
            elif isinstance(value, str) and image.fullmatch(value):
                obj[key] = _ImageURL(value)

class _NanocodeTools:
    def _rpc(self, payload):
        import json as _json, os as _os, socket as _socket
        label = payload.get("tool") or payload["op"]
        data = (_json.dumps({**payload, "ack": True}, separators=(",", ":")) + "\n").encode("utf-8")
        sock_path = _os.environ.get("NANOCODE_TOOL_BRIDGE_SOCK")
        if not sock_path:
            raise _not_dispatched(label)
        if sock_path.startswith("tcp://"):
            token = _os.environ.get("NANOCODE_TOOL_BRIDGE_TOKEN")
            if not token or len(token) != 64 or any(ch not in "0123456789abcdef" for ch in token):
                raise RuntimeError("nanocode tool bridge token is unavailable")
            data = (token + "\n").encode("ascii") + data
            host, _, port = sock_path[6:].rpartition(":")
            family, address = _socket.AF_INET, (host, int(port))
        else:
            family, address = _socket.AF_UNIX, sock_path
        received, cause = bytearray(), None
        with _socket.socket(family, _socket.SOCK_STREAM) as conn:
            try:
                if family == _socket.AF_INET:
                    conn.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
                conn.connect(address)
                conn.sendall(data)
                # Do not SHUT_WR: the bridge reads newline-delimited frames and closes right after replying,
                # which makes macOS shutdown() raise ENOTCONN even when the reply is already buffered.
                while chunk := conn.recv(65536):
                    received += chunk
            except OSError as error:
                cause = error
        data = bytes(received).removeprefix(b'{"dispatched":true}\n')
        if not received:
            raise _not_dispatched(label) from cause
        if not data.endswith(b"\n"):
            raise ToolCallError(
                label,
                f"tools.{label} may have run: its python call ended before the result arrived. "
                "Check effects; do not automatically repeat.",
                structured_result={"outcome": "unknown"},
            ) from cause
        reply = _json.loads(data)
        if b"data:image/" in data.lower():
            _wrap_image_urls(reply)
        if not reply.get("ok"):
            raise ToolCallError(payload.get("tool", ""), reply.get("error", "tool bridge error"))
        return reply

    def _answer(self, label, reply):
        if not reply.get("success", False):
            msg = reply.get("error") or reply.get("output") or f"tool {label} failed"
            raise ToolCallError(label, msg, reply.get("output"), reply.get("structured_result"))
        structured = reply.get("structured_result")
        if structured is not None:
            return structured
        return reply.get("output", "")

    def list(self, /, server=None):
        if server is None:
            return self._rpc({"op": "list"}).get("tools", [])
        return self._answer(f"list({server!r})", self._rpc({"op": "list", "server": server}))

    def search(self, query, /, server=None, limit=None):
        payload = {"op": "search", "query": query, "server": server, "limit": limit}
        return self._answer("search", self._rpc(payload))

    def describe(self, name, /):
        return self._answer(name, self._rpc({"op": "describe", "tool": name}))

    def call(self, name, /, *args, _tool_description=None, **kwargs):
        if args:
            if len(args) == 1 and isinstance(args[0], (dict, str)) and not kwargs:
                arguments = args[0]
            else:
                raise TypeError(f"tools.{name}() expects keyword arguments or a single dict/str argument")
        else:
            arguments = kwargs
        payload = {"op": "call", "tool": name, "arguments": arguments}
        if _tool_description is not None:
            if not isinstance(_tool_description, str):
                raise TypeError("_tool_description must be a string or None")
            payload["tool_description"] = _tool_description
        return self._answer(name, self._rpc(payload))

    def __getattr__(self, name, /):
        if name.startswith("_"):
            raise AttributeError(name)
        if name.startswith("mcp__"):
            return _McpTool(self, name)
        def _invoke(*args, **kwargs):
            return self.call(name, *args, **kwargs)
        _invoke.__name__ = name
        return _invoke

    def __dir__(self):
        base = ["call", "describe", "list", "search"]
        try:
            names = [entry.get("python_name") or entry.get("name") for entry in self.list()]
            return sorted({*base, *(n for n in names if n)})
        except Exception:
            return base

    def __repr__(self):
        try:
            names = [entry.get("python_name") or entry.get("name") for entry in self.list()]
            return f"<NanocodeTools [{', '.join(n for n in names if n)}]>"
        except Exception:
            return "<NanocodeTools>"

class _McpTool:
    def __init__(self, tools, name):
        self._tools = tools
        self.__name__ = name

    def __call__(self, *args, **kwargs):
        return self._tools.call(self.__name__, *args, **kwargs)

    @property
    def __doc__(self):
        import json as _json
        try:
            described = self._tools.describe(self.__name__)
        except ToolCallError as error:
            return str(error)
        parts = [described.get("description") or ""]
        for key, label in (("inputSchema", "Input schema"), ("outputSchema", "Output schema")):
            if described.get(key) is not None:
                parts.append(f"{label}:\n{_json.dumps(described[key], indent=2)}")
        return "\n\n".join(part for part in parts if part)

    def __repr__(self):
        return f"<MCP tool {self.__name__}>"

tools = _NanocodeTools()
"#;

#[derive(Default)]
pub(super) struct Policy {
    pub(super) concurrent: Option<usize>,
    pub(super) guard: Option<CellGuard>,
    sequence: u64,
    dispatches: u64,
    pub(super) unresolved: usize,
    pub(super) dispatched: bool,
    pub(super) late: bool,
    pub(super) exit_code: Option<i32>,
    pub(super) state_lost: bool,
    calls: HashMap<String, u64>,
    refused: usize,
    failures: usize,
    stalled_since: Option<nanocode_platform::Instant>,
    pub(super) stopped: Option<std::borrow::Cow<'static, str>>,
}

impl Policy {
    pub(super) fn new(concurrent: Option<usize>, guard: Option<CellGuard>) -> Self {
        Self {
            concurrent,
            guard,
            ..Self::default()
        }
    }
    fn admit(&mut self, name: &str) -> Result<(), &'static str> {
        if self.concurrent == Some(0) {
            return Err("nested calls are disabled");
        }
        if let Some(guard) = self.guard {
            let count = self.calls.entry(name.to_owned()).or_default();
            if *count >= guard.calls_per_tool {
                self.refused += 1;
                let message = "nested call limit for this tool exceeded";
                if self.refused >= guard.refused_before_stop {
                    self.stopped = Some(std::borrow::Cow::Borrowed(message));
                }
                return Err(message);
            }
            *count += 1;
        }
        Ok(())
    }

    fn start(&mut self, parent: &str, route: NestedToolRoute) -> String {
        match route {
            NestedToolRoute::Direct => {
                self.sequence += 1;
                format!("{parent}/code-{}", self.sequence)
            }
            NestedToolRoute::McpDispatch => {
                self.dispatches += 1;
                self.unresolved += 1;
                format!("{parent}/code-m{}", self.dispatches)
            }
        }
    }

    const fn started(&self) -> u64 {
        self.sequence + self.dispatches
    }

    fn completed(&mut self, success: bool) {
        let Some(guard) = self.guard else {
            return;
        };
        if success {
            self.failures = 0;
            self.stalled_since = None;
        } else {
            self.failures += 1;
            if self.failures >= guard.failing_streak {
                self.stalled_since
                    .get_or_insert_with(nanocode_platform::now);
            }
        }
    }

    pub(super) fn remaining(&self) -> Option<Duration> {
        Some(
            self.guard?
                .failing_stall
                .saturating_sub(nanocode_platform::elapsed(self.stalled_since?)),
        )
    }
}

pub(super) struct BridgeCatalog {
    entries: Vec<Value>,
    lookup: HashMap<String, String>,
    mcp: bool,
}

impl BridgeCatalog {
    pub(super) fn from_toolset(toolset: &dyn CodeModeToolset) -> Self {
        let mut entries = Vec::new();
        let mut lookup = HashMap::new();
        let mut mcp = false;
        for meta in toolset.nested_tool_metadata() {
            let Some(canonical) = meta
                .get("tool_name")
                .or_else(|| meta.get("name"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            if crate::embedded::host_owned_name(canonical) {
                continue;
            }
            if canonical == MCP_DISPATCH_TOOL {
                mcp = true;
                continue;
            }
            let py_name = normalize_python_identifier(canonical);
            let alias = python_tool_alias(canonical);
            lookup.insert(canonical.to_owned(), canonical.to_owned());
            lookup
                .entry(py_name.clone())
                .or_insert_with(|| canonical.to_owned());
            if let Some(alias_name) = &alias {
                lookup
                    .entry(alias_name.clone())
                    .or_insert_with(|| canonical.to_owned());
            }
            let mut entry = json!({
                "name": canonical,
                "python_name": py_name,
                "description": meta.get("description").and_then(Value::as_str).unwrap_or(""),
                "parameters": meta.get("input_schema").cloned().unwrap_or(Value::Null),
            });
            if let Some(alias_name) = alias {
                entry["alias"] = Value::String(alias_name);
            }
            entries.push(entry);
        }
        Self {
            entries,
            lookup,
            mcp,
        }
    }

    fn describe(&self, requested: &str) -> Option<Value> {
        let canonical = self.resolve(requested);
        let mut entry = self
            .entries
            .iter()
            .find(|entry| entry["name"] == canonical)?
            .clone();
        entry["inputSchema"] = entry["parameters"].clone();
        Some(entry)
    }

    fn routes_to_mcp(&self, canonical: &str) -> bool {
        self.mcp && canonical.starts_with("mcp__") && !self.lookup.contains_key(canonical)
    }

    fn resolve(&self, requested: &str) -> String {
        if let Some(canonical) = self.lookup.get(requested) {
            return canonical.clone();
        }
        let normalized = normalize_python_identifier(requested);
        if let Some(canonical) = self.lookup.get(&normalized) {
            return canonical.clone();
        }
        requested.to_owned()
    }
}

enum Completion {
    Direct(NestedToolCall, String),
    Mcp {
        status: Option<NestedToolCall>,
        transport_uncertain: bool,
    },
}

fn valid_status_name(name: &str) -> bool {
    name.len() <= 128
        && name.strip_prefix("mcp__").is_some_and(|suffix| {
            !suffix.is_empty()
                && suffix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        })
}

fn status_call(
    call_id: String,
    name: String,
    success: bool,
    structured_result: Value,
    started_after_ns: u64,
    duration_ns: u64,
) -> NestedToolCall {
    NestedToolCall {
        call_id,
        name,
        input: Value::Null,
        output: ToolOutputBody::Text(String::new()),
        structured_result,
        metadata: Some(
            serde_json::value::to_raw_value(&NestedToolRoute::McpDispatch.receipt(Value::Null))
                .expect("the fixed MCP route receipt is JSON"),
        ),
        success,
        started_after_ns,
        duration_ns,
        settled_after_script: false,
    }
}

fn mcp_call_name(dispatch: &Value) -> Option<String> {
    if dispatch.get("op").and_then(Value::as_str) != Some("call") {
        return None;
    }
    let name = dispatch
        .get("tool")
        .and_then(Value::as_str)
        .filter(|name| valid_status_name(name))
        .unwrap_or("mcp_tool");
    Some(name.to_owned())
}

fn mcp_status_result(success: bool, structured: &Value) -> Value {
    if success {
        return Value::Null;
    }
    let outcome = structured
        .get("structuredContent")
        .and_then(|content| content.get("outcome"))
        .or_else(|| structured.get("outcome"))
        .and_then(Value::as_str);
    if outcome == Some("unknown") {
        json!({"outcome_unknown": true})
    } else if outcome == Some("committed_result_unavailable") {
        json!({"outcome": "committed_result_unavailable"})
    } else {
        Value::Null
    }
}

struct InFlightOutcome<S> {
    admission: Option<nanocode_home::foreground::Admission>,
    stream: S,
    response_line: Vec<u8>,
    completion: Completion,
    success: bool,
    order: u64,
    attachments: CallAttachments,
    receipts: Vec<Arc<dyn ToolReceipt>>,
}

pub(super) struct CallAttachments {
    name: String,
    mcp: bool,
    file: Option<AttachedFile>,
    items: Vec<ToolOutputContent>,
}

struct AttachedFile {
    path: String,
    first_page: Option<u64>,
}

impl CallAttachments {
    pub(super) const fn mcp(&self) -> bool {
        self.mcp
    }
}

const MAX_READ_DOCUMENTS: usize = 4;
pub(super) const MAX_UNFINISHED_IMAGES: usize = 20;

#[derive(Default)]
pub(super) struct BridgeOutput {
    pub(super) calls: Vec<NestedToolCall>,
    pub(super) attachments: BTreeMap<u64, CallAttachments>,
    pub(super) receipts: Vec<Arc<dyn ToolReceipt>>,
    pub(super) running: usize,
}

pub(super) enum Phase<T> {
    Running,
    Draining(T),
}

pub(super) fn attach(
    text: String,
    calls: BTreeMap<u64, CallAttachments>,
    max_images: usize,
    redact: impl Fn(String) -> String,
) -> ToolOutputBody {
    if calls.is_empty() {
        return ToolOutputBody::Text(text);
    }
    let mut content = vec![ToolOutputContent::InputText { text }];
    let (mut position, mut images, mut documents) = (0_usize, 0_usize, 0_usize);
    for CallAttachments {
        name, file, items, ..
    } in calls.into_values()
    {
        let (source, mut pages) = match file {
            Some(AttachedFile { path, first_page }) => (
                format!("{name} {}", Value::String(redact(path))),
                first_page.map(|first| first..),
            ),
            None => (name.clone(), None),
        };
        for item in items {
            let page = pages.as_mut().and_then(Iterator::next);
            let omitted = match &item {
                ToolOutputContent::InputImage { .. } | ToolOutputContent::InputImageFile { .. } => {
                    images += 1;
                    images > max_images
                }
                ToolOutputContent::InputFile { .. } if name == "Read" => {
                    documents += 1;
                    documents > MAX_READ_DOCUMENTS
                }
                _ => false,
            };
            if omitted {
                continue;
            }
            position += 1;
            let page = page.map_or_else(String::new, |page| format!(" page {page}"));
            content.push(ToolOutputContent::InputText {
                text: format!("[attachment {position}: {source}{page}]"),
            });
            content.push(item);
        }
    }
    let omitted = images.saturating_sub(max_images);
    if omitted > 0 {
        content.push(ToolOutputContent::InputText {
            text: format!(
                "[{omitted} more image(s) from inner calls not shown: a call that did not finish shows at most {max_images} images]"
            ),
        });
    }
    let omitted = documents.saturating_sub(MAX_READ_DOCUMENTS);
    if omitted > 0 {
        content.push(ToolOutputContent::InputText {
            text: format!(
                "[{omitted} more PDF document(s) from inner Read calls not shown: one call shows at most {MAX_READ_DOCUMENTS} documents; read fewer PDFs per call]"
            ),
        });
    }
    ToolOutputBody::Content(content)
}

fn attached_file(name: &str, arguments: &Value, metadata: &Value) -> Option<AttachedFile> {
    let field = match name {
        "read" | "view_audio" | "view_pdf" => "path",
        _ => image_reader(name)?,
    };
    Some(AttachedFile {
        path: arguments.get(field)?.as_str()?.to_owned(),
        first_page: metadata["first_page"].as_u64(),
    })
}

pub(super) struct BridgeCallContext<'a> {
    pub(super) token: Option<&'a str>,
    pub(super) catalog: &'a BridgeCatalog,
    pub(super) tools: &'a Arc<dyn CodeModeToolset>,
    pub(super) context: &'a Arc<OwnedToolContext>,
    pub(super) session_context: &'a nanocode_home::SessionContext,
    pub(super) host: &'a dyn nanocode_home::PythonHost,
    pub(super) parent_started: nanocode_platform::Instant,
}

pub(super) async fn serve_bridge<S, A, T>(
    mut accept: impl FnMut() -> A,
    exit: impl Future<Output = T>,
    call_ctx: BridgeCallContext<'_>,
    policy: &mut Policy,
    observer: &mut dyn CodeModeObserver,
    output: &mut BridgeOutput,
    phase: &mut Phase<T>,
) -> Option<()>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    A: Future<Output = io::Result<S>>,
{
    let token: Option<Arc<str>> = call_ctx.token.map(Arc::from);
    let mut exit = std::pin::pin!(exit);
    let mut reading = InOrder::new();
    let mut parsed = VecDeque::new();
    let mut in_flight: InOrder<nanocode_sync::future::BoxFuture<'static, InFlightOutcome<S>>> =
        InOrder::new();
    loop {
        let draining = matches!(phase, Phase::Draining(_));
        if draining && parsed.is_empty() && in_flight.is_empty() {
            break Some(());
        }
        let remaining = if draining { None } else { policy.remaining() };
        if remaining == Some(Duration::ZERO) {
            policy.stopped = Some(std::borrow::Cow::Borrowed(
                "nested calls kept failing without progress",
            ));
        }
        if policy.stopped.is_some() {
            break None;
        }
        if policy
            .concurrent
            .is_none_or(|max| max == 0 || in_flight.len() < max)
            && let Some((stream, request)) = parsed.pop_front()
        {
            if let Some(call) =
                dispatch_bridge_request(stream, request, &call_ctx, policy, observer).await
            {
                in_flight.push(call);
                output.running = in_flight.len();
            }
            continue;
        }
        // Polled in order: the exit is taken only once the backlog is empty and no read is complete.
        nanocode_sync::select! {
            _ = async {
                if let Some(delay) = remaining {
                    nanocode_platform::sleep(delay).await;
                }
            }, if remaining.is_some() => {},
            accepted = accept(), if !draining => {
                match accepted {
                    Ok(stream) => reading.push(read_bridge_request(stream, token.clone())),
                    #[cfg(unix)]
                    Err(error) => {
                        policy.stopped = Some(std::borrow::Cow::Owned(format!(
                            "Python tool bridge failed: {error}"
                        )));
                        break None;
                    }
                    #[cfg(not(unix))]
                    Err(_) => {}
                }
            }
            Some(request) = reading.next(), if !reading.is_empty() => {
                parsed.extend(request);
            }
            value = &mut exit, if !draining => {
                policy.late |= !parsed.is_empty() || !in_flight.is_empty();
                *phase = Phase::Draining(value);
            },
            Some(outcome) = in_flight.next(), if !in_flight.is_empty() => {
                output.running = in_flight.len();
                policy.completed(outcome.success);
                let mut direct = None;
                let settled = match outcome.completion {
                    Completion::Direct(mut call, text_output) => {
                        call.settled_after_script = draining;
                        observer.update_routed(
                            CodeModeUpdate::NestedCallCompleted(&call),
                            NestedToolRoute::Direct,
                        );
                        direct = outcome.admission.map(|work| (work, call.success, text_output));
                        false
                    }
                    Completion::Mcp { status, transport_uncertain } => {
                        if let Some(work) = outcome.admission && !transport_uncertain {
                            work.consumed();
                        }
                        if let Some(call) = status {
                            observer.update_routed(
                                CodeModeUpdate::NestedCallCompleted(&call),
                                NestedToolRoute::McpDispatch,
                            );
                        }
                        !transport_uncertain
                    }
                };
                if !outcome.attachments.items.is_empty() {
                    output.attachments.insert(outcome.order, outcome.attachments);
                }
                let mut stream = outcome.stream;
                let written = stream.write_all(&outcome.response_line).await.is_ok();
                if written && !draining {
                    output.receipts.extend(outcome.receipts);
                }
                let delivered = stream.shutdown().await.is_ok() && written && !draining;
                if settled && (delivered || draining) {
                    policy.unresolved -= 1;
                }
                if let Some((work, success, text_output)) = direct {
                    policy.late |= !delivered;
                    work.settle_nested(delivered, success, || text_output);
                }
            }
        }
    }
}

async fn read_bridge_request<S>(mut stream: S, token: Option<Arc<str>>) -> Option<(S, Value)>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    if let Some(expected) = token.as_deref() {
        let mut line = [0_u8; BRIDGE_TOKEN_LINE_LEN];
        let read = stream.read_exact(&mut line).await;
        let (provided, newline) = line.split_at(BRIDGE_TOKEN_LINE_LEN - 1);
        if read.is_err() || newline != b"\n" || !constant_time_eq(provided, expected.as_bytes()) {
            let reply = json!({"ok": false, "error": "unauthorized bridge request"});
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            return None;
        }
    }
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    match reader.read_line(&mut line).await {
        Ok(0) | Err(_) => return None,
        Ok(_) => {}
    }
    let mut stream = reader.into_inner();
    match serde_json::from_str(&line) {
        Ok(request) => Some((stream, request)),
        Err(error) => {
            let reply = json!({"ok": false, "error": format!("invalid bridge JSON: {error}")});
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            None
        }
    }
}

async fn dispatch_bridge_request<S>(
    mut stream: S,
    mut request: Value,
    call_ctx: &BridgeCallContext<'_>,
    policy: &mut Policy,
    observer: &mut dyn CodeModeObserver,
) -> Option<nanocode_sync::future::BoxFuture<'static, InFlightOutcome<S>>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let catalog = call_ctx.catalog;
    let tools = Arc::clone(call_ctx.tools);
    let context = Arc::clone(call_ctx.context);
    let parent_started = call_ctx.parent_started;
    let ack = request
        .as_object_mut()
        .and_then(|fields| fields.remove("ack"))
        .is_some_and(|ack| ack == true);

    if request.get("op").and_then(Value::as_str) == Some("exec_check") {
        let command = request
            .get_mut("command")
            .map(Value::take)
            .and_then(|value| serde_json::from_value::<nanocode_home::PolicyCommand>(value).ok());
        let cwd = request
            .get("cwd")
            .and_then(Value::as_str)
            .map(std::path::Path::new);
        let result = match (command, cwd) {
            (Some(command), Some(cwd)) if cwd.is_absolute() => {
                call_ctx
                    .host
                    .check_command(call_ctx.session_context, command, cwd)
                    .await
            }
            _ => Err("exec_check requires a command and an absolute cwd".to_owned()),
        };
        let reply = match result {
            Ok(()) => json!({"ok": true}),
            Err(error) => json!({"ok": false, "error": error}),
        };
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }

    let op = request.get("op").and_then(Value::as_str).unwrap_or("call");

    if op == "describe"
        && let Some(name) = request.get("tool").and_then(Value::as_str)
        && let Some(entry) = catalog.describe(name)
    {
        let reply = json!({"ok": true, "success": true, "structured_result": entry});
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }

    let mcp_op = match op {
        "list" => request
            .get("server")
            .is_some_and(|server| !server.is_null()),
        "search" | "describe" => true,
        _ => false,
    };

    if op == "list" && !mcp_op {
        let reply = json!({
            "ok": true,
            "tools": catalog.entries,
        });
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }

    if op != "call" && !mcp_op {
        let reply = json!({"ok": false, "error": format!("unsupported bridge op: {op}")});
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }

    let (canonical_name, arguments, target) = if mcp_op {
        (MCP_DISPATCH_TOOL.to_owned(), request.clone(), None)
    } else {
        let Some(requested_name) = request.get("tool").and_then(Value::as_str) else {
            let reply = json!({"ok": false, "error": "bridge request missing string `tool`"});
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            return None;
        };
        let canonical_name = catalog.resolve(requested_name);
        let arguments = request
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let target = catalog
            .routes_to_mcp(&canonical_name)
            .then(|| json!({"op": "call", "tool": canonical_name, "arguments": arguments}));
        (canonical_name, arguments, target)
    };

    if canonical_name == MCP_DISPATCH_TOOL && !catalog.mcp {
        let error = match catalog.lookup.get(op) {
            Some(native) => format!(
                "tools.{op} is the MCP {op} helper and no MCP servers are reachable from this python cell; call the native tool as tools.call({native:?}, ...)"
            ),
            None => "no MCP servers are reachable from this python cell".to_owned(),
        };
        let reply = json!({"ok": false, "error": error});
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }

    let (route, mcp_name) = if target.is_some() || canonical_name == MCP_DISPATCH_TOOL {
        if target.is_none() && arguments.get("hand").is_some() {
            let reply = json!({"ok":false,"error":"MCP dispatch cannot target another hand; nothing was dispatched"});
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            return None;
        }
        (
            NestedToolRoute::McpDispatch,
            mcp_call_name(target.as_ref().unwrap_or(&arguments)),
        )
    } else {
        if !matches!(arguments, Value::Object(_) | Value::String(_)) {
            let reply =
                json!({"ok": false, "error": "direct tool arguments must be an object or string"});
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            return None;
        }
        (NestedToolRoute::Direct, None)
    };
    if let Err(error) = policy.admit(&canonical_name) {
        let reply = json!({"ok":false,"error":error});
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }
    if ack && stream.write_all(DISPATCHED).await.is_err() {
        return None;
    }
    let call_id = policy.start(&context.call_id, route);
    let order = policy.started();
    let admission = match call_ctx.session_context.foreground(&context.session_id) {
        Some(owner) => match owner.nested(&context.call_id, &call_id, context.turn_id.as_deref()) {
            Ok(work) => Some(work),
            Err(issue) => {
                let issue = issue.to_string();
                let reply = json!({"ok":false,"error":issue});
                let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
                let _ = stream.shutdown().await;
                policy.stopped = Some(std::borrow::Cow::Owned(issue));
                return None;
            }
        },
        None => None,
    };
    let started_after_ns =
        u64::try_from(nanocode_platform::elapsed(parent_started).as_nanos()).unwrap_or(u64::MAX);
    let enabled = call_ctx.session_context.settings.capture_tool_descriptions;
    let observation =
        crate::embedded::tool_observation(request.get("tool_description").filter(|_| enabled));
    let start = match route {
        NestedToolRoute::Direct => Some(canonical_name.as_str()),
        NestedToolRoute::McpDispatch => mcp_name.as_deref(),
    };
    if let Some(name) = start {
        observer.update_routed(
            CodeModeUpdate::NestedCallStarted {
                call_id: &call_id,
                name,
                input: &observation,
            },
            route,
        );
    }

    let fut = async move {
        let call_started = nanocode_platform::now();
        let nested_ctx = ToolContext::new(
            context.model.as_str(),
            context.session_id.as_str(),
            &call_id,
            &[],
            context.output_token_budget,
        )
        .with_shared_history(&context.history)
        .with_root_session_id(context.root_session_id.as_deref())
        .with_instruction_revision(context.instruction_revision)
        .with_host_context(context.host_context.as_deref())
        .with_turn_id(context.turn_id.as_deref())
        .with_tool_settings(context.tool_settings)
        .with_cell_gate(context.cell_gate.as_ref())
        .with_deferred_output();

        let mut output = match target {
            Some(input) => tools.execute_nested(MCP_DISPATCH_TOOL, input, nested_ctx),
            None => tools.execute_nested(&canonical_name, arguments.clone(), nested_ctx),
        }
        .await;
        let duration_ns =
            u64::try_from(nanocode_platform::elapsed(call_started).as_nanos()).unwrap_or(u64::MAX);

        let receipts = output.take_receipts();
        let structured = output.take_structured_result();
        let metadata = match (&output.output, output.metadata.as_deref()) {
            (ToolOutputBody::Content(_), Some(raw)) => {
                serde_json::from_str(raw.get()).unwrap_or_default()
            }
            _ => Value::Null,
        };
        let forward_files = metadata["forward_file_attachments"] == true;
        let (text_output, items) = extract_body_text_and_attachments(&output.output, forward_files);
        let attachments = CallAttachments {
            file: attached_file(&canonical_name, &arguments, &metadata),
            mcp: route == NestedToolRoute::McpDispatch,
            name: mcp_name.clone().unwrap_or_else(|| canonical_name.clone()),
            items,
        };
        let reply = if output.success {
            json!({
                "ok": true,
                "success": true,
                "output": text_output,
                "structured_result": structured,
            })
        } else {
            json!({
                "ok": true,
                "success": false,
                "error": text_output,
                "output": text_output,
                "structured_result": structured,
            })
        };

        let success = output.success;
        let completion = if route == NestedToolRoute::McpDispatch {
            let disposition = mcp_status_result(success, &structured);
            let transport_uncertain = (!success && structured["outcome"] == "unknown")
                || (admission.is_some() && !disposition.is_null());
            let status = mcp_name.map(|name| {
                status_call(
                    call_id,
                    name,
                    success,
                    disposition,
                    started_after_ns,
                    duration_ns,
                )
            });
            Completion::Mcp {
                status,
                transport_uncertain,
            }
        } else {
            let call = NestedToolCall {
                call_id,
                name: canonical_name,
                input: Value::Null,
                output: ToolOutputBody::Text(String::new()),
                structured_result: Value::Null,
                metadata: None,
                success,
                started_after_ns,
                duration_ns,
                settled_after_script: false,
            };
            Completion::Direct(call, text_output)
        };
        InFlightOutcome {
            admission,
            stream,
            response_line: format!("{reply}\n").into_bytes(),
            completion,
            success,
            order,
            attachments,
            receipts,
        }
    };

    Some(Box::pin(fut))
}

fn extract_body_text_and_attachments(
    body: &ToolOutputBody,
    forward_files: bool,
) -> (String, Vec<ToolOutputContent>) {
    match body {
        ToolOutputBody::Text(text) => (text.clone(), Vec::new()),
        ToolOutputBody::Content(items) => {
            let mut texts = Vec::new();
            let mut attachments = Vec::new();
            for item in items {
                match item {
                    ToolOutputContent::InputText { text } => texts.push(text.as_str()),
                    ToolOutputContent::InputImage { .. }
                    | ToolOutputContent::InputImageFile { .. }
                    | ToolOutputContent::InputAudio { .. } => attachments.push(item.clone()),
                    ToolOutputContent::InputFile { .. } if forward_files => {
                        attachments.push(item.clone());
                    }
                    ToolOutputContent::InputFile { .. }
                    | ToolOutputContent::EncryptedContent { .. } => {}
                }
            }
            (texts.join("\n"), attachments)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ToolOutput, contract::ToolCallFuture};
    use nanocode_executor::TcpStream;
    use std::{
        cell::Cell,
        net::SocketAddr,
        pin::Pin,
        process::{Output, Stdio},
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            mpsc,
        },
        task::{Context, Poll},
    };

    const PARALLEL_READS: usize = 4;

    fn image(image_url: String) -> ToolOutputContent {
        ToolOutputContent::InputImage {
            image_url,
            detail: nanocode_types_core::ImageDetail::High,
        }
    }

    fn document(file_data: String) -> ToolOutputContent {
        ToolOutputContent::InputFile {
            file_data,
            filename: None,
            detail: None,
        }
    }

    fn flat(body: ToolOutputBody) -> Vec<String> {
        let ToolOutputBody::Content(items) = body else {
            panic!("expected attachments");
        };
        items
            .into_iter()
            .map(|item| match item {
                ToolOutputContent::InputText { text } => text,
                ToolOutputContent::InputImage { image_url, .. } => image_url,
                ToolOutputContent::InputFile { file_data, .. } => file_data,
                other => panic!("unexpected item {other:?}"),
            })
            .collect()
    }

    struct MockToolset {
        calls: AtomicUsize,
        reads_done: AtomicUsize,
        read_paths: nanocode_sync::Atom<Vec<String>>,
        exited: Arc<AtomicBool>,
        mcp: bool,
        search: bool,
    }

    impl CodeModeToolset for MockToolset {
        fn nested_tool_metadata(&self) -> Vec<Value> {
            let mut tools = vec![json!({
                "name": "echo_text",
                "description": "Echo input",
                "input_schema": {"type": "object"}
            })];
            if self.search {
                tools.push(json!({
                    "name": "search",
                    "description": "A native tool named search",
                    "input_schema": {"type": "object"}
                }));
            }
            if self.mcp {
                tools
                    .push(json!({"name": "mcp__cua_repl__js", "input_schema": {"type": "object"}}));
                tools.push(json!({
                    "name": MCP_DISPATCH_TOOL,
                    "description": "- `alpha`: alpha fixture server",
                    "input_schema": {"type": "object"}
                }));
            }
            tools
        }

        fn execute_nested<'a>(
            &'a self,
            name: &'a str,
            input: Value,
            context: ToolContext<'a>,
        ) -> ToolCallFuture<'a, ToolOutput> {
            assert!(context.deferred_output());
            let earlier = self.calls.fetch_add(1, Ordering::SeqCst);
            if name == "Read" {
                self.read_paths
                    .update(|paths| paths.push(input["file_path"].as_str().unwrap().to_owned()));
            }
            Box::pin(async move {
                if name == "hold" {
                    while !self.exited.load(Ordering::SeqCst) || input["forever"] == true {
                        nanocode_platform::sleep(Duration::from_millis(1)).await;
                    }
                }
                if name == "Read" {
                    let path = input["file_path"].as_str().expect("a path");
                    if path != "alone.png" {
                        while self.reads_done.load(Ordering::SeqCst) != PARALLEL_READS - 1 - earlier
                        {
                            nanocode_platform::sleep(Duration::from_millis(1)).await;
                        }
                        self.reads_done.fetch_add(1, Ordering::SeqCst);
                    }
                    let url = format!("https://files.test/{path}");
                    if path.ends_with(".pdf") {
                        return ToolOutput::content(vec![document(url)])
                            .with_metadata(json!({"forward_file_attachments": true}));
                    }
                    return ToolOutput::content(vec![image(url)]);
                }
                if name == MCP_DISPATCH_TOOL {
                    if input["query"] == "disconnect"
                        || input["arguments"]["failure"] == "transport"
                    {
                        return ToolOutput::outcome_unknown("channel closed");
                    }
                    if input["arguments"]["failure"] == "failed" {
                        return ToolOutput::error("the outcome is unknown");
                    }
                    if let Some(outcome) = input["arguments"]["failure"].as_str() {
                        return ToolOutput::error("private error").with_structured_result(json!({
                            "isError": true, "content": [],
                            "structuredContent": {"outcome": outcome, "detail": "private"}
                        }));
                    }
                    let reply = match input["op"].as_str() {
                        Some("describe") => json!({
                            "description": "Echo the given text back",
                            "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}
                        }),
                        _ => json!({"dispatched": input}),
                    };
                    return ToolOutput::json(&reply)
                        .with_structured_result(reply)
                        .with_metadata(json!({"private": true}));
                }
                if matches!(name, "echo_input" | "apply_patch") {
                    return ToolOutput::json(&input).with_structured_result(input);
                }
                let text = input["text"].as_str().unwrap_or("");
                ToolOutput::text(format!("{name}:{text}"))
            })
        }
    }

    #[derive(Default)]
    struct RecordingObserver {
        started: Vec<String>,
        inputs: Vec<Value>,
        capture: bool,
        track: bool,
        dispatched: Vec<String>,
        statuses: Vec<(bool, Value)>,
        completed: Vec<String>,
        late: Vec<String>,
        started_ids: Vec<String>,
        completed_ids: Vec<String>,
    }

    impl CodeModeObserver for RecordingObserver {
        fn update_routed(
            &mut self,
            update: CodeModeUpdate<'_>,
            route: crate::embedded::NestedToolRoute,
        ) {
            if route == NestedToolRoute::McpDispatch {
                match &update {
                    CodeModeUpdate::NestedCallStarted { name, input, .. } => {
                        if !self.capture {
                            assert!(input.is_null());
                        }
                        self.dispatched.push((*name).to_owned());
                    }
                    CodeModeUpdate::NestedCallCompleted(call) => {
                        assert!(call.input.is_null());
                        assert!(
                            matches!(&call.output, ToolOutputBody::Text(text) if text.is_empty())
                        );
                        assert_eq!(json!(call.metadata), route.receipt(Value::Null));
                        self.statuses
                            .push((call.success, call.structured_result.clone()));
                    }
                    CodeModeUpdate::Notification(_) => panic!("unexpected MCP notification"),
                }
            }
            if let CodeModeUpdate::NestedCallCompleted(call) = &update
                && route == NestedToolRoute::Direct
            {
                assert!(call.input.is_null());
                assert!(call.structured_result.is_null());
                assert!(call.metadata.is_none());
                assert!(matches!(&call.output, ToolOutputBody::Text(text) if text.is_empty()));
            }
            self.update(update);
        }

        fn update(&mut self, update: CodeModeUpdate<'_>) {
            match update {
                CodeModeUpdate::NestedCallStarted {
                    call_id,
                    name,
                    input,
                } => {
                    self.started_ids.push(call_id.to_owned());
                    self.started.push(name.to_owned());
                    self.inputs.push(input.clone());
                }
                CodeModeUpdate::NestedCallCompleted(call) => {
                    self.completed_ids.push(call.call_id.clone());
                    if call.settled_after_script {
                        self.late.push(call.name.clone());
                    }
                    self.completed.push(call.name.clone());
                }
                CodeModeUpdate::Notification(_) => {}
            }
        }
    }

    struct Bridge {
        tools: Arc<MockToolset>,
        context: Arc<OwnedToolContext>,
        observer: RecordingObserver,
        output: BridgeOutput,
        policy: Policy,
        accepted: Cell<usize>,
        foreground: Option<Arc<nanocode_home::foreground::Foreground>>,
    }

    impl Bridge {
        fn new() -> Self {
            Self::serving(false, false)
        }

        fn serving(mcp: bool, search: bool) -> Self {
            Self {
                tools: Arc::new(MockToolset {
                    calls: AtomicUsize::new(0),
                    reads_done: AtomicUsize::new(0),
                    read_paths: Default::default(),
                    exited: Arc::default(),
                    mcp,
                    search,
                }),
                context: Arc::new(OwnedToolContext::new(
                    "test-model",
                    "session-bridge",
                    "call-1",
                    Arc::default(),
                    4096,
                )),
                observer: RecordingObserver::default(),
                output: BridgeOutput::default(),
                policy: Policy::default(),
                accepted: Cell::new(0),
                foreground: None,
            }
        }

        async fn serve<S, A, T>(
            &mut self,
            mut accept: impl FnMut() -> A,
            token: Option<&str>,
            exit: impl Future<Output = T>,
        ) -> T
        where
            S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
            A: Future<Output = io::Result<S>>,
        {
            let tools: Arc<dyn CodeModeToolset> = self.tools.clone();
            let catalog = BridgeCatalog::from_toolset(tools.as_ref());
            let accepted = &self.accepted;
            let mut phase = Phase::Running;
            let session_context = nanocode_home::SessionContext::new(
                std::env::temp_dir(),
                nanocode_home::SessionSettings {
                    capture_tool_descriptions: self.observer.capture,
                    ..Default::default()
                },
                Vec::new(),
                nanocode_home::SessionShell::Disabled,
                None,
            );
            if self.observer.track {
                self.foreground = Some(
                    session_context
                        .track_foreground("session-bridge")
                        .expect("foreground"),
                );
            }
            serve_bridge(
                move || {
                    let stream = accept();
                    async move {
                        let stream = stream.await;
                        accepted.set(accepted.get() + 1);
                        stream
                    }
                },
                exit,
                BridgeCallContext {
                    token,
                    catalog: &catalog,
                    tools: &tools,
                    context: &self.context,
                    session_context: &session_context,
                    host: &nanocode_process::NativePythonHost,
                    parent_started: nanocode_platform::now(),
                },
                &mut self.policy,
                &mut self.observer,
                &mut self.output,
                &mut phase,
            )
            .await
            .expect("the bridge serves until its exit future resolves");
            match phase {
                Phase::Draining(value) => value,
                Phase::Running => panic!("the bridge settled before its exit future resolved"),
            }
        }

        fn exit_after(&self, calls: usize) -> impl Future<Output = ()> + use<> {
            let tools = Arc::clone(&self.tools);
            async move {
                while tools.calls.load(Ordering::SeqCst) < calls {
                    nanocode_platform::sleep(Duration::from_millis(1)).await;
                }
                tools.exited.store(true, Ordering::SeqCst);
            }
        }

        async fn run_python(&mut self, script: &str) -> Value {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            self.serve(
                || listener.accept(),
                listener.auth_token(),
                python(script, listener.env_vars()),
            )
            .await
        }

        fn calls(&self) -> usize {
            self.tools.calls.load(Ordering::SeqCst)
        }
    }

    fn runtime() -> nanocode_executor::Runtime {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("executor")
    }

    async fn python(script: &str, (sock, token): (OsString, Option<OsString>)) -> Value {
        let python = if cfg!(windows) { "python" } else { "python3" };
        let mut cmd = nanocode_executor::process::Command::new(python);
        cmd.arg("-I")
            .arg("-c")
            .arg(format!("{BOOTSTRAP_PY}\n{script}"))
            .env("NANOCODE_TOOL_BRIDGE_SOCK", sock)
            .env_remove("NANOCODE_TOOL_BRIDGE_TOKEN")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(token) = token {
            cmd.env("NANOCODE_TOOL_BRIDGE_TOKEN", token);
        }
        let output: Output = cmd
            .spawn()
            .expect("spawn python")
            .wait_with_output()
            .await
            .expect("python output");
        assert!(
            output.status.success(),
            "python failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("json stdout from python")
    }

    async fn tcp_request(addr: SocketAddr, token: &str, request: &Value) -> io::Result<Value> {
        let mut stream = TcpStream::connect(addr).await?;
        stream
            .write_all(format!("{token}\n{request}\n").as_bytes())
            .await?;
        stream.shutdown().await?;
        let mut reply = Vec::new();
        stream.read_to_end(&mut reply).await?;
        serde_json::from_slice(&reply).map_err(io::Error::other)
    }

    #[test]
    fn tcp_bridge_enforces_auth_token_and_serves_python_bootstrap_client() {
        runtime().block_on(async {
            let listener = TcpBridgeListener::bind().expect("bind loopback bridge");
            let mut bridge = Bridge::new();
            let script = "
import json, os
token = os.environ['NANOCODE_TOOL_BRIDGE_TOKEN']
os.environ['NANOCODE_TOOL_BRIDGE_TOKEN'] = '0' * len(token)
try:
    tools.echo_text(text='denied')
    raise AssertionError('the bridge ran a call with a wrong token')
except (RuntimeError, OSError):
    pass
del os.environ['NANOCODE_TOOL_BRIDGE_TOKEN']
try:
    tools.list()
    raise AssertionError('the client called the bridge without a token')
except RuntimeError:
    pass
os.environ['NANOCODE_TOOL_BRIDGE_TOKEN'] = 'a'
try:
    tools.list()
    raise AssertionError('the client called the bridge with a short token')
except RuntimeError:
    pass
os.environ['NANOCODE_TOOL_BRIDGE_TOKEN'] = token
listed = [entry['name'] for entry in tools.list()]
print(json.dumps({'listed': listed, 'result': tools.echo_text(text='hello-win-tcp')}))
";
            let parsed = bridge
                .serve(
                    || listener.accept(),
                    listener.auth_token(),
                    python(script, listener.env_vars()),
                )
                .await;
            assert_eq!(
                parsed,
                json!({"listed": ["echo_text"], "result": "echo_text:hello-win-tcp"})
            );
            assert_eq!(bridge.accepted.get(), 3);
            assert_eq!(bridge.calls(), 1);
            assert_eq!(bridge.observer.started, vec!["echo_text"]);
            assert_eq!(bridge.observer.completed, vec!["echo_text"]);
        });
    }

    #[test]
    fn pre_auth_tcp_peers_cannot_block_an_authenticated_call() {
        runtime().block_on(async {
            let listener = TcpBridgeListener::bind().expect("bind loopback bridge");
            let (addr, token) = (listener.addr, listener.token.clone());
            let mut bridge = Bridge::new();
            let call = |text: &str| {
                json!({"op": "call", "tool": "echo_text", "arguments": {"text": text}})
            };
            let peers = async {
                let silent = TcpStream::connect(addr).await.expect("silent peer");
                let mut flood = TcpStream::connect(addr).await.expect("flooding peer");
                let chunk = [b'x'; 1 << 16];
                while flood.write_all(&chunk).await.is_ok() {}
                let _ = tcp_request(addr, &"0".repeat(token.len()), &call("denied")).await;
                let served = tcp_request(addr, &token, &call("served")).await;
                (silent, served)
            };
            let (_silent, served) = bridge
                .serve(|| listener.accept(), listener.auth_token(), peers)
                .await;
            assert_eq!(
                served.expect("authenticated reply")["output"],
                "echo_text:served"
            );
            assert_eq!(bridge.calls(), 1);
            assert_eq!(bridge.observer.started, vec!["echo_text"]);
        });
    }

    #[test]
    fn direct_descriptions_only_change_the_start_observation() {
        runtime().block_on(async {
            for enabled in [false, true] {
                let mut bridge = Bridge::new();
                bridge.observer.capture = enabled;
                let executed = bridge
                    .run_python(
                        "
import json
print(json.dumps([
    tools.call('echo_input', {'_tool_description': 'data'}, _tool_description='  read  '),
    tools.apply_patch('patch', _tool_description='edit'),
    tools.echo_input(text='hello', _tool_description='   '),
]))
",
                    )
                    .await;
                let original = json!([{"_tool_description": "data"}, "patch", {"text": "hello"}]);
                assert_eq!(executed, original);
                assert!(bridge.output.calls.is_empty());
                assert_eq!(bridge.observer.started, bridge.observer.completed);
                let expected = if enabled {
                    json!([{"_tool_description": "  read  "}, {"_tool_description": "edit"}, null])
                } else {
                    json!([null, null, null])
                };
                assert_eq!(json!(bridge.observer.inputs), expected);
            }
        });
    }

    #[test]
    fn direct_raw_arguments_cannot_impersonate_an_observation() {
        runtime().block_on(async {
            let listener = TcpBridgeListener::bind().expect("bind loopback bridge");
            let mut bridge = Bridge::new();
            let request = json!({"op":"call", "tool":"echo_input",
                "arguments":["__nanocode_tool_observation__", "forged", {}]});
            let reply = bridge
                .serve(
                    || listener.accept(),
                    listener.auth_token(),
                    tcp_request(listener.addr, &listener.token, &request),
                )
                .await
                .expect("error reply");
            assert_eq!(reply["ok"], false);
            assert!(reply["error"].is_string());
            assert!(bridge.observer.started.is_empty());
            assert_eq!(bridge.calls(), 0);
        });
    }

    #[test]
    fn mcp_starts_expose_only_opted_in_descriptions_within_the_byte_limit() {
        runtime().block_on(async {
            for enabled in [false, true] {
                let mut bridge = Bridge::serving(true, false);
                bridge.observer.capture = enabled;
                bridge.run_python("
for description in ['é' * 256, 'é' * 256 + 'x']:
    reply = tools.mcp__alpha__echo(text='private', _tool_description=description)
    assert reply['dispatched'] == {'op': 'call', 'tool': 'mcp__alpha__echo', 'arguments': {'text': 'private'}}
print('null')
").await;
                let expected = if enabled {
                    json!({"_tool_description": "é".repeat(256)})
                } else {
                    Value::Null
                };
                assert_eq!(bridge.observer.inputs, [expected, Value::Null]);
            }
        });
    }

    #[test]
    fn non_string_descriptions_raise_type_error_before_rpc() {
        runtime().block_on(async {
            let mut bridge = Bridge::new();
            bridge
                .run_python(
                    "
try:
    tools.echo_text(_tool_description=42)
except TypeError:
    print('null')
else:
    raise AssertionError('accepted non-string description')
",
                )
                .await;
            assert_eq!(bridge.accepted.get(), 0);
        });
    }

    #[test]
    fn unserializable_argument_raises_type_error_before_opening_the_bridge() {
        runtime().block_on(async {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            let mut bridge = Bridge::new();
            let script = "
import json, pathlib
kept = []
try:
    tools.echo_text(path=pathlib.Path('lease'))
except TypeError as error:
    kept.append(error)
print(json.dumps({'kept': len(kept), 'result': tools.echo_text(text='after-type-error')}))
";
            let parsed = bridge
                .serve(
                    || listener.accept(),
                    listener.auth_token(),
                    python(script, listener.env_vars()),
                )
                .await;
            assert_eq!(
                parsed,
                json!({"kept": 1, "result": "echo_text:after-type-error"})
            );
            assert_eq!(bridge.accepted.get(), 1);
        });
    }

    #[test]
    fn mcp_names_route_through_the_dispatcher_and_stay_out_of_the_listing() {
        runtime().block_on(async {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            let mut bridge = Bridge::serving(true, false);
            let script = "
import json, pydoc
try:
    tools.call('nanocode_mcp', {'op':'list', 'server':'alpha', 'hand':'other'})
except ToolCallError as error:
    assert 'nothing was dispatched' in str(error)
else:
    raise AssertionError('cross-hand dispatch escaped')
doc = pydoc.render_doc(tools.mcp__alpha__echo, renderer=pydoc.plaintext)
try:
    tools.search('disconnect')
except ToolCallError:
    pass
for name, failure in [('mcp__alpha__fail', 'failed'), ('mcp__', 'failed'), ('mcp__bad.name', 'transport'),
                      ('mcp__' + 'a' * 124, 'unknown'), (None, 'committed_result_unavailable')]:
    request = {'op': 'call', 'arguments': {'failure': failure}}
    if name is not None:
        request['tool'] = name
    try:
        tools.call('nanocode_mcp', request)
    except ToolCallError:
        pass
    else:
        raise AssertionError('expected a dispatch failure')
print(json.dumps({
    'listed': [entry['name'] for entry in tools.list()],
    'called': tools.mcp__alpha__echo(text='hi', hand='argument'),
    'searched': tools.search('echo', server='alpha', limit=3),
    'per_server': tools.list(server='alpha'),
    'doc': 'Echo the given text back' in doc and '\"text\"' in doc,
    'native': tools.echo_text(text='still-native'),
    'cua': tools.mcp__cua_repl__js(text='also-native'),
}))
";
            let parsed = bridge
                .serve(
                    || listener.accept(),
                    listener.auth_token(),
                    python(script, listener.env_vars()),
                )
                .await;
            assert_eq!(
                parsed,
                json!({
                    "listed": ["echo_text", "mcp__cua_repl__js"],
                    "cua": "mcp__cua_repl__js:also-native",
                    "called": {"dispatched": {"op": "call", "tool": "mcp__alpha__echo", "arguments": {"text": "hi", "hand": "argument"}}},
                    "searched": {"dispatched": {"op": "search", "query": "echo", "server": "alpha", "limit": 3}},
                    "per_server": {"dispatched": {"op": "list", "server": "alpha"}},
                    "doc": true,
                    "native": "echo_text:still-native",
                })
            );
            assert_eq!(bridge.observer.dispatched, [
                "mcp__alpha__fail", "mcp_tool", "mcp_tool", "mcp_tool", "mcp_tool", "mcp__alpha__echo",
            ]);
            assert_eq!(bridge.observer.statuses, [
                (false, Value::Null),
                (false, Value::Null),
                (false, json!({"outcome_unknown": true})),
                (false, json!({"outcome_unknown": true})),
                (false, json!({"outcome": "committed_result_unavailable"})),
                (true, Value::Null),
            ]);
            assert_eq!(bridge.policy.unresolved, 2);
            assert_eq!(bridge.observer.completed, bridge.observer.started);
            assert!(bridge.output.calls.is_empty());
            assert_eq!(bridge.observer.started.len(), bridge.observer.dispatched.len() + 2);
        });
    }

    #[test]
    fn mcp_helpers_fail_plainly_where_no_dispatcher_is_reachable() {
        runtime().block_on(async {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            let mut bridge = Bridge::new();
            let script = "
import json
try:
    tools.search('echo')
    outcome = 'searched'
except RuntimeError as error:
    outcome = str(error)
for args in ({}, {'hand':'other'}):
    try:
        tools.call('nanocode_mcp', args)
    except ToolCallError as error:
        assert str(error) == outcome
    else:
        raise AssertionError('unavailable dispatcher reached the host')
print(json.dumps({'outcome': outcome}))
";
            let parsed = bridge
                .serve(
                    || listener.accept(),
                    listener.auth_token(),
                    python(script, listener.env_vars()),
                )
                .await;
            assert_eq!(
                parsed,
                json!({"outcome": "no MCP servers are reachable from this python cell"})
            );
            assert_eq!(bridge.calls(), 0);
            assert!(bridge.observer.started.is_empty());
            assert!(bridge.observer.completed.is_empty());
        });
    }

    #[test]
    fn helper_methods_win_over_native_tools_of_the_same_name() {
        runtime().block_on(async {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            let mut bridge = Bridge::serving(true, true);
            let script = "
import json
print(json.dumps({
    'helper': tools.search('echo'),
    'native': tools.call('search', text='n'),
}))
";
            let parsed = bridge
                .serve(
                    || listener.accept(),
                    listener.auth_token(),
                    python(script, listener.env_vars()),
                )
                .await;
            assert_eq!(
                parsed,
                json!({
                    "helper": {"dispatched": {"op": "search", "query": "echo", "server": null, "limit": null}},
                    "native": "search:n",
                })
            );
        });
        runtime().block_on(async {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            let mut bridge = Bridge::serving(false, true);
            let script = "
import json
try:
    tools.search('echo')
    outcome = 'searched'
except RuntimeError as error:
    outcome = str(error)
print(json.dumps({'outcome': outcome}))
";
            let parsed = bridge
                .serve(
                    || listener.accept(),
                    listener.auth_token(),
                    python(script, listener.env_vars()),
                )
                .await;
            assert_eq!(
                parsed,
                json!({"outcome": "tools.search is the MCP search helper and no MCP servers are reachable from this python cell; call the native tool as tools.call(\"search\", ...)"})
            );
            assert_eq!(bridge.calls(), 0);
        });
    }

    #[test]
    fn python_rpc_reads_reply_after_peer_closes_and_under_parallel_load() {
        runtime().block_on(async {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            let mut bridge = Bridge::new();
            let script = r#"
import concurrent.futures, json, os, socket, tempfile, threading

# Deterministic regression for macOS ENOTCONN when peer replies and closes before read.
with tempfile.TemporaryDirectory() as tmp:
    if hasattr(socket, "AF_UNIX") and os.name != "nt":
        addr = os.path.join(tmp, "b.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(addr)
        sock_env, tok_env = addr, None
    else:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        host, port = srv.getsockname()
        sock_env, tok_env = f"tcp://{host}:{port}", "5e" * 32
    srv.listen(4)
    closed = threading.Event()
    def serve():
        conn, _ = srv.accept()
        with conn:
            with conn.makefile("rb") as f:
                f.readline(65536)
                if tok_env is not None:
                    f.readline(65536)
            conn.sendall(b'{"ok":true,"success":true,"output":"peer-closed"}\n')
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        closed.set()
    t = threading.Thread(target=serve)
    t.start()

    real_socket = socket.socket
    client_thread = threading.current_thread()
    class WaitForPeerClose(real_socket):
        def sendall(self, data, *args, **kwargs):
            super().sendall(data, *args, **kwargs)
            if threading.current_thread() is client_thread:
                assert closed.wait(timeout=5), "bridge did not close after replying"

    orig_sock_env = os.environ.get("NANOCODE_TOOL_BRIDGE_SOCK")
    orig_tok_env = os.environ.get("NANOCODE_TOOL_BRIDGE_TOKEN")
    os.environ["NANOCODE_TOOL_BRIDGE_SOCK"] = sock_env
    if tok_env is not None:
        os.environ["NANOCODE_TOOL_BRIDGE_TOKEN"] = tok_env
    else:
        os.environ.pop("NANOCODE_TOOL_BRIDGE_TOKEN", None)
    socket.socket = WaitForPeerClose
    try:
        deterministic = tools.echo_text(text="ignored")
    finally:
        socket.socket = real_socket
        if orig_sock_env is not None:
            os.environ["NANOCODE_TOOL_BRIDGE_SOCK"] = orig_sock_env
        if orig_tok_env is not None:
            os.environ["NANOCODE_TOOL_BRIDGE_TOKEN"] = orig_tok_env
        else:
            os.environ.pop("NANOCODE_TOOL_BRIDGE_TOKEN", None)
        t.join(timeout=5)
        srv.close()

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    parallel = list(ex.map(lambda i: tools.echo_text(text=f"p{i}"), range(32)))

print(json.dumps({"deterministic": deterministic, "count": len(parallel), "first": parallel[0], "last": parallel[-1]}))
"#;
            let parsed = bridge
                .serve(
                    || listener.accept(),
                    listener.auth_token(),
                    python(script, listener.env_vars()),
                )
                .await;
            assert_eq!(
                parsed,
                json!({
                    "deterministic": "peer-closed",
                    "count": 32,
                    "first": "echo_text:p0",
                    "last": "echo_text:p31",
                })
            );
            assert_eq!(bridge.calls(), 32);
        });
    }

    const HOLD_IN_THREADS: &str = "
import json
from concurrent.futures import ThreadPoolExecutor
def hold(n):
    try:
        return tools.hold(text=n, forever=FOREVER)
    except ToolCallError as error:
        return error.structured_result['outcome']
with ThreadPoolExecutor(2) as pool:
    print(json.dumps(sorted(pool.map(hold, 'ab'))))
";

    #[test]
    fn calls_running_when_the_code_ends_still_reply() {
        runtime().block_on(async {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            let mut bridge = Bridge::new();
            bridge.observer.track = true;
            let exit = bridge.exit_after(2);
            let script = format!("FOREVER = False{HOLD_IN_THREADS}");
            let client = python(&script, listener.env_vars());
            let serve = bridge.serve(|| listener.accept(), listener.auth_token(), exit);
            let ((), replies) = nanocode_sync::join!(serve, client);
            assert_eq!(replies, json!(["hold:a", "hold:b"]));
            assert_eq!(bridge.observer.late, ["hold", "hold"]);
            assert!(bridge.output.calls.is_empty());
            let mut outputs: Vec<_> = bridge
                .foreground
                .expect("tracked")
                .drain()
                .await
                .expect("settled")
                .into_iter()
                .map(|receipt| receipt.output)
                .collect();
            outputs.sort();
            assert_eq!(outputs, ["hold:a", "hold:b"]);
        });
    }

    struct Sent {
        request: Vec<u8>,
        client: mpsc::Sender<Vec<u8>>,
    }

    impl AsyncRead for Sent {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _context: &mut Context<'_>,
            buf: &mut nanocode_io::ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            buf.put_slice(&std::mem::take(&mut self.request));
            Poll::Ready(Ok(()))
        }
    }

    impl AsyncWrite for Sent {
        fn poll_write(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            Poll::Ready(match self.client.send(buf.to_vec()) {
                Ok(()) => Ok(buf.len()),
                Err(_) => Err(io::ErrorKind::BrokenPipe.into()),
            })
        }

        fn poll_flush(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[test]
    fn requests_waiting_when_the_code_ends_run_unless_their_client_is_gone() {
        runtime().block_on(async {
            let mut bridge = Bridge::serving(true, false);
            bridge.policy.concurrent = Some(1);
            let mut clients = Vec::new();
            let mut backlog = VecDeque::new();
            for tool in ["hold", "hold", "mcp__alpha__echo"] {
                let request = json!({"op": "call", "tool": tool, "arguments": {}, "ack": true});
                let (client, replies) = mpsc::channel();
                backlog.push_back(Sent {
                    request: format!("{request}\n").into_bytes(),
                    client,
                });
                clients.push(replies);
            }
            drop(clients.pop());
            let exit = bridge.exit_after(1);
            let accept = || {
                let next = backlog.pop_front();
                async move {
                    match next {
                        Some(stream) => Ok(stream),
                        None => std::future::pending().await,
                    }
                }
            };
            bridge.serve(accept, None, exit).await;
            for replies in clients {
                let received = replies.into_iter().collect::<Vec<_>>().concat();
                let received = String::from_utf8(received).expect("UTF-8 frames");
                let (ack, reply) = received.split_once('\n').expect("two frames");
                assert_eq!(ack, r#"{"dispatched":true}"#);
                assert!(reply.contains(r#""output":"hold:""#), "{reply}");
            }
            assert_eq!(bridge.calls(), 2);
            assert_eq!(bridge.observer.started, ["hold", "hold"]);
            assert_eq!(bridge.policy.unresolved, 0);
        });
    }

    #[test]
    fn a_cut_drain_tells_started_calls_from_calls_that_never_ran() {
        runtime().block_on(async {
            let listener = BridgeListener::bind().expect("bind platform bridge");
            let mut bridge = Bridge::new();
            bridge.policy.concurrent = Some(1);
            let exit = bridge.exit_after(1);
            let exited = Arc::clone(&bridge.tools.exited);
            let script = format!("FOREVER = True{HOLD_IN_THREADS}");
            let client = python(&script, listener.env_vars());
            let cut = async {
                let serve = bridge.serve(|| listener.accept(), listener.auth_token(), exit);
                nanocode_sync::select! {
                    () = serve => panic!("the drain ended while a call was running"),
                    () = async {
                        while !exited.load(Ordering::SeqCst) {
                            nanocode_platform::sleep(Duration::from_millis(1)).await;
                        }
                    } => {}
                }
                drop(listener);
            };
            let ((), outcomes) = nanocode_sync::join!(cut, client);
            assert_eq!(outcomes, json!(["not_dispatched", "unknown"]));
            assert_eq!((bridge.calls(), bridge.output.running), (1, 1));
        });
    }

    #[test]
    fn parallel_media_keeps_call_order_and_names_its_file() {
        runtime().block_on(async {
            let mut bridge = Bridge::new();
            bridge
                .run_python(&format!(
                    "
from concurrent.futures import ThreadPoolExecutor
paths = [f'q{{i}}.{{(\"png\", \"pdf\")[i % 2]}}' for i in range({PARALLEL_READS})]
with ThreadPoolExecutor({PARALLEL_READS}) as pool:
    list(pool.map(lambda path: tools.Read(file_path=path), paths))
print('null')
"
                ))
                .await;
            assert!(bridge.output.calls.is_empty());
            assert!(bridge.observer.inputs.iter().all(Value::is_null));
            bridge.observer.completed_ids.reverse();
            assert_eq!(bridge.observer.started_ids, bridge.observer.completed_ids);
            let called = bridge.tools.read_paths.get();
            assert_eq!(called.len(), PARALLEL_READS);
            let mut expected = vec!["out".to_owned()];
            for (index, path) in called.iter().enumerate() {
                expected.push(format!("[attachment {}: Read \"{path}\"]", index + 1));
                expected.push(format!("https://files.test/{path}"));
            }
            let attachments = std::mem::take(&mut bridge.output.attachments);
            let body = attach("out".into(), attachments, usize::MAX, |path| path);
            assert_eq!(flat(body), expected);

            let mut bridge = Bridge::new();
            bridge
                .run_python("tools.Read(file_path='alone.png'); print('null')")
                .await;
            let attachments = std::mem::take(&mut bridge.output.attachments);
            let body = attach("out".into(), attachments, usize::MAX, |path| path);
            assert_eq!(
                flat(body),
                [
                    "out",
                    "[attachment 1: Read \"alone.png\"]",
                    "https://files.test/alone.png"
                ]
            );
        });
    }

    #[test]
    fn attachment_limits_and_labels() {
        let calls = |name: &str, count: usize, item: fn(String) -> ToolOutputContent| {
            (0..count)
                .map(|index| {
                    let call = CallAttachments {
                        name: name.to_owned(),
                        file: Some(AttachedFile {
                            path: format!("{index}"),
                            first_page: None,
                        }),
                        items: vec![item(format!("{index}"))],
                        mcp: false,
                    };
                    (index as u64, call)
                })
                .collect::<BTreeMap<_, _>>()
        };
        let items = |body: ToolOutputBody| {
            let flat = flat(body);
            let labels = flat.iter().filter(|text| text.starts_with("[attachment"));
            (
                labels.count(),
                flat.last().expect("the output text").clone(),
            )
        };
        let same = |path: String| path;

        let (shown, last) = items(attach(String::new(), calls("Read", 6, document), 1, same));
        assert_eq!(shown, MAX_READ_DOCUMENTS);
        assert!(last.starts_with("[2 more PDF document(s)"), "{last}");
        let (shown, last) = items(attach(String::new(), calls("read", 6, document), 1, same));
        assert_eq!((shown, last.as_str()), (6, "5"));
        let (shown, last) = items(attach(String::new(), calls("Read", 6, image), 5, same));
        assert_eq!(shown, 5);
        assert!(last.starts_with("[1 more image(s)"), "{last}");

        let mut secret = calls("Read", 2, image);
        let file = secret.get_mut(&0).expect("the first call").file.as_mut();
        file.expect("its file").path = "/tmp/a\"b\\c.png".to_owned();
        let body = attach(String::new(), secret, usize::MAX, |path| {
            path.replace("a\"b\\c", "[REDACTED]")
        });
        assert_eq!(
            flat(body)[1],
            "[attachment 1: Read \"/tmp/[REDACTED].png\"]"
        );
    }

    #[test]
    fn extract_body_forwards_input_audio_and_flagged_input_file_attachments() {
        let body = ToolOutputBody::Content(vec![
            ToolOutputContent::InputText {
                text: "loaded media".to_owned(),
            },
            ToolOutputContent::InputAudio {
                audio_url: "data:audio/pcm;base64,AAAA".to_owned(),
                format: Some(nanocode_types_core::responses::InputAudioFormat::pcm(
                    16_000,
                )),
            },
            ToolOutputContent::InputFile {
                file_data: "data:application/pdf;base64,JVBERi0=".to_owned(),
                filename: Some("spec.pdf".to_owned()),
                detail: Some(nanocode_types_core::FileDetail::High),
            },
        ]);

        let (text, attachments) = extract_body_text_and_attachments(&body, true);
        assert_eq!(text, "loaded media");
        assert_eq!(attachments.len(), 2);
        assert!(matches!(
            &attachments[0],
            ToolOutputContent::InputAudio { format: Some(fmt), .. } if fmt.sample_rate == 16_000
        ));
        assert!(matches!(
            &attachments[1],
            ToolOutputContent::InputFile {
                filename: Some(name),
                detail: Some(nanocode_types_core::FileDetail::High),
                ..
            } if name == "spec.pdf"
        ));

        let (_, without_files) = extract_body_text_and_attachments(&body, false);
        let call = CallAttachments {
            name: "view_audio".to_owned(),
            file: attached_file("view_audio", &json!({"path": "clip.pcm"}), &Value::Null),
            items: without_files,
            mcp: false,
        };
        let output = attach(text, BTreeMap::from([(0, call)]), usize::MAX, |path| path);
        let ToolOutputBody::Content(items) = output else {
            panic!("expected audio attachment");
        };
        let [
            _,
            ToolOutputContent::InputText { text },
            ToolOutputContent::InputAudio { .. },
        ] = items.as_slice()
        else {
            panic!("expected labeled audio, got {items:?}");
        };
        assert_eq!(text, "[attachment 1: view_audio \"clip.pcm\"]");
    }
}
