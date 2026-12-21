use std::{collections::BTreeMap, path::Path};

use nanocode::tools::mcp::McpServer;
use serde::Deserialize;
use serde_json::Value;

use crate::host::ModelClients;

pub const FILE: &str = "mcp.json";

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Config {
    mcp_servers: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Server {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
        cwd: Option<String>,
    },
    Http {
        url: String,
        #[serde(default)]
        headers: BTreeMap<String, String>,
    },
}

pub fn apply(clients: ModelClients, home: &Path) -> Result<ModelClients, String> {
    let path = home.join(FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(clients),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    let config: Config =
        serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
    config
        .mcp_servers
        .into_iter()
        .try_fold(clients, |clients, (name, mut entry)| {
            if let Value::Object(fields) = &mut entry
                && !fields.contains_key("type")
            {
                fields.insert("type".to_owned(), Value::from("stdio"));
            }
            let server = serde_json::from_value::<Server>(entry)
                .map_err(|error| format!("{}: server {name}: {error}", path.display()))?;
            Ok(clients.mcp_server(name, server.build()))
        })
}

impl Server {
    fn build(self) -> McpServer {
        match self {
            Self::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let server = env.into_iter().fold(
                    McpServer::stdio(command).args(args),
                    |server, (name, value)| server.env(name, value),
                );
                match cwd {
                    Some(cwd) => server.cwd(cwd),
                    None => server,
                }
            }
            Self::Http { url, headers } => headers
                .into_iter()
                .fold(McpServer::http(url), |server, (name, value)| {
                    server.header(name, value)
                }),
        }
    }
}

#[cfg(all(test, unix))]
#[test]
fn mcp_direct_dispatch_requires_deferred_access() {
    use nanocode::tools::{
        ToolContext, ToolInput, Tools,
        attachment::RunnerPool,
        mcp::{Mcp, McpToolExposure},
        runtime::ToolRuntime,
    };

    const SERVER: &str = r#"
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    result = {
        "initialize": {
            "protocolVersion": request.get("params", {}).get("protocolVersion"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fixture", "version": "1"},
        },
        "tools/list": {"tools": [{"name": "ping", "inputSchema": {"type": "object"}}]},
        "tools/call": {"content": [{"type": "text", "text": "pong"}]},
    }[request["method"]]
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"#;
    nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            for (exposure, direct) in [
                (McpToolExposure::CodeModeOnly, false),
                (McpToolExposure::DeferredOnly, true),
                (McpToolExposure::DeferredAndCodeMode, true),
            ] {
                let server = McpServer::stdio("python3")
                    .args(["-c", SERVER])
                    .tool_exposure(exposure);
                let mcp = Mcp::builder()
                    .on_demand()
                    .server("fixture", server)
                    .build()
                    .unwrap();
                assert_eq!(mcp.handle().reload("fixture").await.unwrap(), 1);
                let tools = Tools::builder().add(mcp).build().unwrap();
                for pool in [false, true] {
                    let tools = if pool {
                        tools.clone().with_runner_pool(RunnerPool::new())
                    } else {
                        tools.clone()
                    };
                    let runtime = ToolRuntime::new_with_tools(
                        ".",
                        Vec::new(),
                        &tools,
                        std::sync::Arc::new(nanocode_home::SessionContext::new(
                            std::env::temp_dir(),
                            nanocode_home::SessionSettings::default(),
                            Vec::new(),
                            nanocode_home::SessionShell::Disabled,
                            None,
                        )),
                    );
                    let name = "mcp__fixture__ping";
                    assert!(runtime.contains(name));
                    let (_, nested) =
                        nanocode::tools::__private::try_model_contract(&runtime, "session")
                            .unwrap();
                    assert_eq!(
                        nested.iter().any(|(_, tool)| tool == name),
                        exposure != McpToolExposure::DeferredOnly
                    );
                    let input = ToolInput::Function(
                        serde_json::value::to_raw_value(&serde_json::json!({})).unwrap(),
                    );
                    let context = ToolContext::new("model", "session", "call", &[], usize::MAX);
                    let output = runtime.execute_tool(name, input, context).await.unwrap();
                    assert_eq!(
                        output.success, direct,
                        "{exposure:?}, pool={pool}: {:?}",
                        output.output
                    );
                    if direct {
                        assert!(matches!(output.output, nanocode::tools::contract::ToolOutputBody::Text(text) if text.contains("pong")));
                    }
                    assert_eq!(runtime.can_call_direct(name), direct);
                }
            }
        });
}
