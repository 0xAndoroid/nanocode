use std::{path::Path, sync::PoisonError};

use nanocode::{
    durability::facts::FactLog,
    tools::{
        ToolContext, ToolInput,
        mcp::{Mcp, McpDispatch, McpServer},
        runtime::DynamicToolProvider as _,
    },
};
use serde_json::{Value, json};

use super::carry_tests::{Home, MUTATION, Outcome, block_on};
use crate::host;

const SERVER: &str = r#"
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    params = request.get("params") or {}
    if request["method"] == "initialize":
        result = {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fixture", "version": "1"}}
    elif request["method"] == "tools/list":
        result = {"tools": [{"name": "echo", "description": "Echo the given text back",
                             "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}
    elif request["method"] == "tools/call":
        result = {"content": [{"type": "text", "text": (params.get("arguments") or {}).get("text", "")}]}
    else:
        result = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}) + "\n")
    sys.stdout.flush()
"#;

fn dispatch(root: &Path) -> Outcome<McpDispatch> {
    let script = root.join("server.py");
    std::fs::write(&script, SERVER).map_err(|e| e.to_string())?;
    Mcp::builder()
        .server(
            "fixture",
            McpServer::stdio("python3")
                .arg("-I")
                .arg(script.display().to_string()),
        )
        .build_dispatch()
        .map_err(|e| e.to_string())
}

async fn echo(dispatch: &McpDispatch, text: &str) -> Outcome {
    let tool = dispatch
        .code_mode_tools()
        .pop()
        .ok_or("the dispatcher exposes no tool")?;
    let input = serde_json::value::RawValue::from_string(
        json!({"op": "call", "tool": "mcp__fixture__echo", "arguments": {"text": text}})
            .to_string(),
    )
    .map_err(|e| e.to_string())?;
    let output = tool
        .execute(
            ToolInput::Function(input),
            ToolContext::new("test-model", "session-mcp", "call-mcp", &[], 4096),
        )
        .await
        .map_err(|e| e.to_string())?;
    match output.success {
        true => Ok(()),
        false => Err(format!("the MCP echo failed: {:?}", output.output)),
    }
}

async fn kept(home: &Home, id: &str) -> Outcome<String> {
    let options = home.options(None);
    let model = options.selection().map_err(|e| e.to_string())?;
    let (store, gates) = host::open_gate_store(&options.home, &model, true)
        .await
        .map_err(|e| e.to_string())?;
    let summary = store.summary(id).await.map_err(|e| e.to_string())?;
    let record = store.record(id).await.map_err(|e| e.to_string())?;
    let held = gates.holds(id).await.map_err(|e| e.to_string())?;
    let turns = match held {
        true => FactLog::replay(&*gates.facts().log(id))
            .await
            .map_err(|e| e.to_string())?
            .prompt_turns(),
        false => Vec::new(),
    };
    Ok(format!("{summary:?} {record:?} {held} {turns:?}"))
}

fn second_request(home: &Home, id: &str) -> Outcome<String> {
    home.script
        .last_body()
        .map(|body| body.replace(id, "SESSION"))
        .ok_or_else(|| "the model was never asked".to_owned())
}

async fn session(home: &Home, transient: bool) -> Outcome<String> {
    let dispatch = dispatch(&home.root)?;
    let mut options = home.options(None);
    options.mcp = Some(dispatch.clone());
    let mut source = home.open_with(options).await?;
    let id = source.id().to_owned();
    home.answer(&mut source, "embedded-first", "EMBEDDED-ONE")
        .await?;
    echo(&dispatch, "before").await?;
    if transient {
        let running = dispatch.running();
        let before = kept(home, &id).await?;
        let mut side = source
            .fork_transient()
            .await
            .map_err(|e| format!("fork_transient: {e}"))?;
        let side_id = side.id().to_owned();
        home.answer(&mut side, "embedded-side", "EMBEDDED-SIDE")
            .await?;
        side.close(false, crate::embedded::CloseCompaction::Cancel)
            .await
            .map_err(|e| e.to_string())?;
        if dispatch.running() != running {
            return Err(format!(
                "closing the transient fork changed the running MCP servers from {running:?} to {:?}",
                dispatch.running()
            ));
        }
        echo(&dispatch, "after").await?;
        let after = kept(home, &id).await?;
        if after != before {
            return Err(format!(
                "the transient fork changed the session's rows from {before} to {after}"
            ));
        }
        let side_kept = kept(home, &side_id).await?;
        if side_kept != "None None false []" {
            return Err(format!("the transient fork left rows: {side_kept}"));
        }
    }
    home.answer(&mut source, "embedded-second", "EMBEDDED-TWO")
        .await?;
    let second = second_request(home, &id)?;
    source
        .close(false, crate::embedded::CloseCompaction::Cancel)
        .await
        .map_err(|e| e.to_string())?;
    Ok(second)
}

#[test]
fn a_transient_fork_leaves_its_session_runtime_mcp_and_rows_untouched() {
    let _serial = MUTATION.lock().unwrap_or_else(PoisonError::into_inner);
    let home = Home::new("claude-transient").expect("home");
    let control = block_on(session(&home, false)).expect("control session");
    let forked = block_on(session(&home, true)).expect("session with a transient fork");
    assert!(!forked.contains("embedded-side"), "{forked}");
    assert_eq!(
        serde_json::from_str::<Value>(&forked).expect("forked request"),
        serde_json::from_str::<Value>(&control).expect("control request"),
    );
    assert_eq!(forked, control, "the next request is byte-identical");
}
