use std::{future::poll_fn, io, pin::Pin, process::Stdio, time::Duration};

use nanocode_executor::process::{ChildStderr, Command};
use nanocode_io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use nanocode_mcp::{Inbound, Message, Outgoing, RpcError, jsonrpc::PARSE_ERROR};
use nanocode_sync::StreamExt;
use serde_json::Value;

use nanocode_process::ProcessGroupGuard;

const MAX_MCP_STDIO_MESSAGE_BYTES: usize = 8 * 1024 * 1024;
const MCP_STDIO_EXIT_TIMEOUT: Duration = Duration::from_secs(2);
const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";

pub fn spawn(
    mut command: Command,
    outgoing: Outgoing,
    inbound: Inbound,
    stderr: Stdio,
) -> io::Result<Option<ChildStderr>> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(stderr)
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command.spawn()?;
    let pid = child
        .id()
        .ok_or_else(|| io::Error::other("spawned MCP server without a process identifier"))?;
    let process_group = ProcessGroupGuard::new(pid);
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("spawned MCP server without stdout"))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("spawned MCP server without stdin"))?;
    let stderr = child.stderr.take();

    drop(nanocode_platform::spawn_task(read_messages(
        stdout,
        inbound.clone(),
        cfg!(unix),
    )));
    drop(nanocode_platform::spawn_task(async move {
        let mut outgoing = outgoing;
        while let Some(message) = outgoing.next().await {
            if let Err(error) = write_message(&mut stdin, &message).await {
                nanocode_trace::error!("error writing MCP stdio message: {error}");
                inbound.close();
                break;
            }
            #[cfg(unix)]
            inbound.child_flushed(&message);
        }
        drop(stdin);
        let mut process_group = process_group;
        let terminated = process_group.terminate_and_disarm();
        let waited = match nanocode_platform::timeout(MCP_STDIO_EXIT_TIMEOUT, child.wait()).await {
            Ok(result) => result.map(|_| ()),
            Err(_) => child.kill().await,
        };
        if let Err(error) = terminated.and(waited) {
            nanocode_trace::debug!("failed to stop MCP stdio server: {error}");
        }
    }));
    Ok(stderr)
}

pub fn connect(
    reader: impl AsyncRead + Unpin + Send + 'static,
    mut writer: impl AsyncWrite + Unpin + Send + 'static,
    outgoing: Outgoing,
    inbound: Inbound,
) {
    drop(nanocode_platform::spawn_task(read_messages(
        reader,
        inbound.clone(),
        false,
    )));
    drop(nanocode_platform::spawn_task(async move {
        let mut outgoing = outgoing;
        while let Some(message) = outgoing.next().await {
            if let Err(error) = write_message(&mut writer, &message).await {
                nanocode_trace::error!("error writing MCP stream message: {error}");
                inbound.close();
                break;
            }
        }
    }));
}

async fn write_message(stdin: &mut (impl AsyncWrite + Unpin), message: &Message) -> io::Result<()> {
    let mut line = message.to_vec().map_err(io::Error::other)?;
    line.push(b'\n');
    stdin.write_all(&line).await?;
    stdin.flush().await
}

async fn read_messages(stdout: impl AsyncRead + Unpin, inbound: Inbound, direct_child: bool) {
    let mut reader = BufReader::new(stdout);
    let mut writes = 0;
    let mut line = Vec::new();
    loop {
        line.clear();
        let start = match read_line(
            &mut reader,
            &mut line,
            direct_child.then_some(&inbound),
            &mut writes,
        )
        .await
        {
            Ok(None) => {
                inbound.close_because("MCP server closed its output");
                return;
            }
            Ok(Some(start)) => start,
            Err(error) => {
                nanocode_trace::error!("error reading MCP stdio message: {error}");
                inbound.close_because(error.to_string());
                return;
            }
        };
        let content = line.strip_suffix(b"\n").unwrap_or(&line);
        let content = content.strip_suffix(b"\r").unwrap_or(content);
        let content = content.strip_prefix(UTF8_BOM).unwrap_or(content);
        match Message::from_slice(content) {
            Ok(message) => {
                let delivered = if start > 0 {
                    inbound.deliver_child(message, content, start)
                } else {
                    inbound.deliver(message)
                };
                if !delivered {
                    return;
                }
            }
            Err(error) if inbound.is_modern() => {
                inbound.close_because(format!("invalid modern MCP message: {error}"));
                return;
            }
            Err(error) if ignorable_notification(content) => {
                nanocode_trace::trace!("ignoring non-standard MCP stdio notification: {error}");
            }
            Err(error) => {
                nanocode_trace::debug!("parse error on incoming MCP stdio message: {error}");
                let reply = Message::Error {
                    id: None,
                    error: RpcError::new(PARSE_ERROR, "Parse error"),
                };
                if !inbound.send(reply) {
                    return;
                }
            }
        }
    }
}

fn ignorable_notification(content: &[u8]) -> bool {
    serde_json::from_slice::<Value>(content).is_ok_and(|value| {
        value.get("id").is_none() && value.get("method").is_some_and(Value::is_string)
    })
}

async fn read_line(
    reader: &mut BufReader<impl AsyncRead + Unpin>,
    line: &mut Vec<u8>,
    child: Option<&Inbound>,
    writes: &mut u64,
) -> io::Result<Option<u64>> {
    let mut start = None;
    loop {
        if reader.buffer().is_empty() {
            poll_fn(|cx| {
                *writes = child.map_or(0, Inbound::child_writes);
                Pin::new(&mut *reader).poll_fill_buf(cx).map_ok(|_| ())
            })
            .await
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("failed to read MCP server output: {error}"),
                )
            })?;
        }
        let available = reader.buffer();
        if available.is_empty() {
            return Ok((!line.is_empty()).then_some(0));
        }
        start.get_or_insert(*writes);
        let (taken, complete) = match available.iter().position(|byte| *byte == b'\n') {
            Some(index) => (index + 1, true),
            None => (available.len(), false),
        };
        if line.len().saturating_add(taken) > MAX_MCP_STDIO_MESSAGE_BYTES.saturating_add(1) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "MCP server sent a message over {} MiB",
                    MAX_MCP_STDIO_MESSAGE_BYTES / (1024 * 1024)
                ),
            ));
        }
        line.extend_from_slice(&available[..taken]);
        reader.consume(taken);
        if complete {
            return Ok(start);
        }
    }
}
