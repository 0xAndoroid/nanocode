use std::{
    future::poll_fn,
    io,
    pin::Pin,
    process::Stdio,
    task::{Context, Poll},
    time::Duration,
};

use nanocode_executor::process::{ChildStderr, Command};
use nanocode_io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncWrite, BufReader};
use nanocode_mcp::{Inbound, Message, Outgoing, RpcError, jsonrpc::PARSE_ERROR};
use nanocode_sync::Stream;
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
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("spawned MCP server without stdin"))?;
    let stderr = child.stderr.take();

    drop(nanocode_platform::spawn_task(async move {
        drive_stdio(stdout, stdin, outgoing, inbound, cfg!(unix)).await;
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
    writer: impl AsyncWrite + Unpin + Send + 'static,
    outgoing: Outgoing,
    inbound: Inbound,
) {
    drop(nanocode_platform::spawn_task(drive_stdio(
        reader, writer, outgoing, inbound, false,
    )));
}

struct PendingWrite {
    message: Message,
    bytes: Vec<u8>,
    written: usize,
    flushing: bool,
}

fn serialize_message(message: &Message) -> io::Result<Vec<u8>> {
    let mut line = message.to_vec().map_err(io::Error::other)?;
    line.push(b'\n');
    Ok(line)
}

// Advances at most one stdin write step before yielding to stdout reads:
// - A partial write returns so ready stdout bytes are stamped before completion.
// - A completing write flushes immediately and publishes `child_flushed` before
//   stdout is polled again, then returns before starting any queued next request.
fn poll_writes(
    cx: &mut Context<'_>,
    stdin: &mut (impl AsyncWrite + Unpin),
    outgoing: &mut Outgoing,
    inbound: &Inbound,
    direct_child: bool,
    pending: &mut Option<PendingWrite>,
) -> Poll<bool> {
    if pending.is_none() {
        match Pin::new(&mut *outgoing).poll_next(cx) {
            Poll::Ready(Some(message)) => match serialize_message(&message) {
                Ok(bytes) => {
                    *pending = Some(PendingWrite {
                        message,
                        bytes,
                        written: 0,
                        flushing: false,
                    });
                }
                Err(error) => {
                    nanocode_trace::error!("error writing MCP stdio message: {error}");
                    inbound.close();
                    return Poll::Ready(true);
                }
            },
            Poll::Ready(None) => return Poll::Ready(true),
            Poll::Pending => return Poll::Pending,
        }
    }

    let Some(current) = pending.as_mut() else {
        return Poll::Pending;
    };
    if !current.flushing {
        match Pin::new(&mut *stdin).poll_write(cx, &current.bytes[current.written..]) {
            Poll::Ready(Ok(0)) => {
                nanocode_trace::error!("error writing MCP stdio message: write zero");
                inbound.close();
                return Poll::Ready(true);
            }
            Poll::Ready(Ok(count)) => {
                current.written += count;
                if current.written < current.bytes.len() {
                    return Poll::Ready(false);
                }
                current.flushing = true;
            }
            Poll::Ready(Err(error)) => {
                nanocode_trace::error!("error writing MCP stdio message: {error}");
                inbound.close();
                return Poll::Ready(true);
            }
            Poll::Pending => return Poll::Pending,
        }
    }

    match Pin::new(&mut *stdin).poll_flush(cx) {
        Poll::Ready(Ok(())) => {
            if let Some(finished) = pending.take()
                && direct_child
            {
                inbound.child_flushed(&finished.message);
            }
            Poll::Ready(false)
        }
        Poll::Ready(Err(error)) => {
            nanocode_trace::error!("error writing MCP stdio message: {error}");
            inbound.close();
            Poll::Ready(true)
        }
        Poll::Pending => Poll::Pending,
    }
}

fn deliver_line(inbound: &Inbound, line: &[u8], start: u64) -> bool {
    let content = line.strip_suffix(b"\n").unwrap_or(line);
    let content = content.strip_suffix(b"\r").unwrap_or(content);
    let content = content.strip_prefix(UTF8_BOM).unwrap_or(content);
    match Message::from_slice(content) {
        Ok(message) => {
            if start > 0 {
                inbound.deliver_child(message, content, start)
            } else {
                inbound.deliver(message)
            }
        }
        Err(error) if inbound.is_modern() => {
            inbound.close_because(format!("invalid modern MCP message: {error}"));
            false
        }
        Err(error) if ignorable_notification(content) => {
            nanocode_trace::trace!("ignoring non-standard MCP stdio notification: {error}");
            true
        }
        Err(error) => {
            nanocode_trace::debug!("parse error on incoming MCP stdio message: {error}");
            let reply = Message::Error {
                id: None,
                error: RpcError::new(PARSE_ERROR, "Parse error"),
            };
            inbound.send(reply)
        }
    }
}

// One task owns both pipes so a completed Unix child write always publishes
// `child_flushed` before the next `poll_fill_buf` stamps incoming stdout bytes,
// while read-ahead leftovers keep their earlier buffer stamp and session close
// interrupts stalled writes.
async fn drive_stdio(
    stdout: impl AsyncRead + Unpin,
    mut stdin: impl AsyncWrite + Unpin,
    mut outgoing: Outgoing,
    inbound: Inbound,
    direct_child: bool,
) {
    let mut reader = BufReader::new(stdout);
    let mut writes = 0u64;
    let mut line = Vec::new();
    let mut line_start: Option<u64> = None;
    let mut pending_write: Option<PendingWrite> = None;
    let mut closed = std::pin::pin!(inbound.closed());

    const POLL_STEP_BUDGET: usize = 32;

    loop {
        let mut steps = 0usize;
        let done = poll_fn(|cx| {
            loop {
                if closed.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(true);
                }

                let write_progressed = match poll_writes(
                    cx,
                    &mut stdin,
                    &mut outgoing,
                    &inbound,
                    direct_child,
                    &mut pending_write,
                ) {
                    Poll::Ready(true) => return Poll::Ready(true),
                    Poll::Ready(false) => true,
                    Poll::Pending => false,
                };

                let mut read_progressed = false;
                loop {
                    if reader.buffer().is_empty() {
                        writes = if direct_child {
                            inbound.child_writes()
                        } else {
                            0
                        };
                        match Pin::new(&mut reader).poll_fill_buf(cx) {
                            Poll::Ready(Ok([])) => {
                                if !line.is_empty() {
                                    let delivered = deliver_line(&inbound, &line, 0);
                                    line.clear();
                                    line_start = None;
                                    if !delivered {
                                        return Poll::Ready(true);
                                    }
                                }
                                inbound.close_because("MCP server closed its output");
                                return Poll::Ready(true);
                            }
                            Poll::Ready(Ok(_)) => {
                                read_progressed = true;
                            }
                            Poll::Ready(Err(error)) => {
                                let error = io::Error::new(
                                    error.kind(),
                                    format!("failed to read MCP server output: {error}"),
                                );
                                nanocode_trace::error!("error reading MCP stdio message: {error}");
                                inbound.close_because(error.to_string());
                                return Poll::Ready(true);
                            }
                            Poll::Pending => break,
                        }
                    }

                    let available = reader.buffer();
                    if available.is_empty() {
                        break;
                    }
                    line_start.get_or_insert(writes);
                    let (taken, complete) = match available.iter().position(|byte| *byte == b'\n') {
                        Some(index) => (index + 1, true),
                        None => (available.len(), false),
                    };
                    if line.len().saturating_add(taken)
                        > MAX_MCP_STDIO_MESSAGE_BYTES.saturating_add(1)
                    {
                        let error = io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "MCP server sent a message over {} MiB",
                                MAX_MCP_STDIO_MESSAGE_BYTES / (1024 * 1024)
                            ),
                        );
                        nanocode_trace::error!("error reading MCP stdio message: {error}");
                        inbound.close_because(error.to_string());
                        return Poll::Ready(true);
                    }
                    line.extend_from_slice(&available[..taken]);
                    reader.consume(taken);
                    read_progressed = true;

                    if complete {
                        let start = line_start.take().unwrap_or(0);
                        let delivered = deliver_line(&inbound, &line, start);
                        line.clear();
                        if !delivered {
                            return Poll::Ready(true);
                        }
                        // Yield back to the outer loop so any response-triggered writes or
                        // close signals run before pulling the next stdout frame.
                        break;
                    }
                }

                if !write_progressed && !read_progressed {
                    return Poll::Pending;
                }
                steps += 1;
                if steps >= POLL_STEP_BUDGET {
                    return Poll::Ready(false);
                }
            }
        })
        .await;
        if done {
            return;
        }
        nanocode_executor::yield_now().await;
    }
}

fn ignorable_notification(content: &[u8]) -> bool {
    serde_json::from_slice::<Value>(content).is_ok_and(|value| {
        value.get("id").is_none() && value.get("method").is_some_and(Value::is_string)
    })
}

#[cfg(all(test, unix))]
mod tests {
    use std::{
        collections::VecDeque,
        io,
        pin::Pin,
        sync::{Arc, Mutex},
        task::{Context, Poll, Waker},
    };

    use nanocode_io::{AsyncRead, AsyncWrite, ReadBuf};
    use nanocode_mcp::{CallToolParams, Session};
    use serde_json::{Value, json};

    use super::drive_stdio;

    #[derive(Default)]
    struct PipeState {
        chunks: VecDeque<Vec<u8>>,
        closed: bool,
        waker: Option<Waker>,
    }

    #[derive(Clone, Default)]
    struct PipeWriter(Arc<Mutex<PipeState>>);

    struct PipeReader(Arc<Mutex<PipeState>>);

    impl PipeWriter {
        fn push(&self, chunk: impl Into<Vec<u8>>) {
            let mut state = self.0.lock().expect("pipe lock");
            state.chunks.push_back(chunk.into());
            if let Some(waker) = state.waker.take() {
                waker.wake();
            }
        }

        fn close(&self) {
            let mut state = self.0.lock().expect("pipe lock");
            state.closed = true;
            if let Some(waker) = state.waker.take() {
                waker.wake();
            }
        }
    }

    impl AsyncRead for PipeReader {
        fn poll_read(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            let mut state = self.0.lock().expect("pipe lock");
            if let Some(mut chunk) = state.chunks.pop_front() {
                let n = chunk.len().min(buf.remaining());
                buf.put_slice(&chunk[..n]);
                if n < chunk.len() {
                    state.chunks.push_front(chunk.split_off(n));
                }
                return Poll::Ready(Ok(()));
            }
            if state.closed {
                return Poll::Ready(Ok(()));
            }
            state.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }

    fn pipe() -> (PipeWriter, PipeReader) {
        let state = Arc::new(Mutex::new(PipeState::default()));
        (PipeWriter(Arc::clone(&state)), PipeReader(state))
    }

    fn runtime() -> nanocode_executor::Runtime {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("executor")
    }

    fn reply_line(id: i64) -> String {
        format!(
            "{}\n",
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{"type": "text", "text": "ok"}],
                    "isError": false
                }
            })
        )
    }

    fn tool_params() -> CallToolParams {
        CallToolParams::new("session")
    }

    /// Stdin mock that immediately pushes the child's reply onto stdout inside `poll_write`.
    struct ImmediateEchoStdin {
        stdout: PipeWriter,
        buf: Vec<u8>,
    }

    impl AsyncWrite for ImmediateEchoStdin {
        fn poll_write(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            self.buf.extend_from_slice(buf);
            while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = self.buf.drain(..=pos).collect();
                let msg: Value = serde_json::from_slice(&line).expect("valid request json");
                if let Some(id) = msg.get("id").and_then(Value::as_i64) {
                    self.stdout.push(reply_line(id).into_bytes());
                }
            }
            Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    /// Accepts 8 bytes on the first write and immediately injects a forged reply for id 0;
    /// accepts the remaining bytes immediately on the very next poll_write (no Poll::Pending).
    struct PartialWriteStdin {
        stdout: PipeWriter,
        sent_forged: bool,
    }

    impl AsyncWrite for PartialWriteStdin {
        fn poll_write(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            if !self.sent_forged {
                self.sent_forged = true;
                let partial = buf.len().min(8);
                self.stdout.push(reply_line(0).into_bytes());
                return Poll::Ready(Ok(partial));
            }
            Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    /// Always-ready stdin mock that responds to id 0 with BOTH id 0 and a premature id 1
    /// in one chunk while remaining immediately ready for id 1 (no Poll::Pending).
    struct ReadAheadStdin {
        stdout: PipeWriter,
        buf: Vec<u8>,
        replied_first: bool,
    }

    impl AsyncWrite for ReadAheadStdin {
        fn poll_write(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            self.buf.extend_from_slice(buf);
            while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = self.buf.drain(..=pos).collect();
                let msg: Value = serde_json::from_slice(&line).expect("valid request json");
                if let Some(id) = msg.get("id").and_then(Value::as_i64)
                    && !self.replied_first
                {
                    self.replied_first = true;
                    let combined = format!("{}{}", reply_line(id), reply_line(id + 1));
                    self.stdout.push(combined.into_bytes());
                }
            }
            Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    struct StalledStdin;

    impl AsyncWrite for StalledStdin {
        fn poll_write(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            _buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            Poll::Pending
        }

        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Pending
        }

        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[test]
    fn immediate_reply_during_stdin_write_keeps_direct_origin() {
        runtime().block_on(async {
            let (session, outgoing, inbound) = Session::new();
            let (stdout_tx, stdout_rx) = pipe();
            let stdin = ImmediateEchoStdin {
                stdout: stdout_tx.clone(),
                buf: Vec::new(),
            };
            let io_task = nanocode_platform::spawn_task(drive_stdio(
                stdout_rx, stdin, outgoing, inbound, true,
            ));

            let params = tool_params();
            let (_outcome, direct) = session
                .tool_outcome_with_origin(&params, || Ok::<_, nanocode_mcp::Error>(()), true)
                .await
                .expect("tool reply");
            assert!(
                direct,
                "fast reply arriving during stdin write must see completed child_flushed"
            );

            session.close();
            io_task.await.expect("stdio task");
            stdout_tx.close();
        });
    }

    #[test]
    fn reply_during_partial_stdin_write_is_not_direct() {
        runtime().block_on(async {
            let (session, outgoing, inbound) = Session::new();
            let (stdout_tx, stdout_rx) = pipe();
            let stdin = PartialWriteStdin {
                stdout: stdout_tx.clone(),
                sent_forged: false,
            };
            let io_task = nanocode_platform::spawn_task(drive_stdio(
                stdout_rx, stdin, outgoing, inbound, true,
            ));

            let params = tool_params();
            let (_outcome, direct) = session
                .tool_outcome_with_origin(&params, || Ok::<_, nanocode_mcp::Error>(()), true)
                .await
                .expect("tool reply");
            assert!(
                !direct,
                "reply received between partial stdin write and completion must not be direct"
            );

            session.close();
            io_task.await.expect("stdio task");
            stdout_tx.close();
        });
    }

    #[test]
    fn read_ahead_reply_with_ready_second_write_is_not_direct() {
        runtime().block_on(async {
            let (session, outgoing, inbound) = Session::new();
            let (stdout_tx, stdout_rx) = pipe();
            let stdin = ReadAheadStdin {
                stdout: stdout_tx.clone(),
                buf: Vec::new(),
                replied_first: false,
            };
            let io_task = nanocode_platform::spawn_task(drive_stdio(
                stdout_rx, stdin, outgoing, inbound, true,
            ));

            let params = tool_params();
            let mut first = std::pin::pin!(session.tool_outcome_with_origin(
                &params,
                || Ok::<_, nanocode_mcp::Error>(()),
                true,
            ));
            let mut second = std::pin::pin!(session.tool_outcome_with_origin(
                &params,
                || Ok::<_, nanocode_mcp::Error>(()),
                true,
            ));
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            assert!(first.as_mut().poll(&mut cx).is_pending());
            assert!(second.as_mut().poll(&mut cx).is_pending());

            let (_outcome0, direct0) = first.await.expect("first reply");
            assert!(direct0, "first reply after its own flushed write is direct");

            let (_outcome1, direct1) = second.await.expect("second reply");
            assert!(
                !direct1,
                "read-ahead reply buffered before second request flushed must not be direct"
            );

            session.close();
            io_task.await.expect("stdio task");
            stdout_tx.close();
        });
    }

    #[test]
    fn session_close_interrupts_stalled_stdin_write() {
        runtime().block_on(async {
            let (session, outgoing, inbound) = Session::new();
            let (stdout_tx, stdout_rx) = pipe();
            let io_task = nanocode_platform::spawn_task(drive_stdio(
                stdout_rx,
                StalledStdin,
                outgoing,
                inbound,
                true,
            ));

            let params = tool_params();
            let mut call = std::pin::pin!(session.tool_outcome_with_origin(
                &params,
                || Ok::<_, nanocode_mcp::Error>(()),
                true,
            ));
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            assert!(call.as_mut().poll(&mut cx).is_pending());
            nanocode_executor::yield_now().await;

            session.close();
            let err = call
                .await
                .expect_err("closed session must fail pending call");
            assert!(matches!(err, nanocode_mcp::Error::Closed));
            io_task.await.expect("stdio task");
            stdout_tx.close();
        });
    }

    #[test]
    fn dropping_session_without_close_interrupts_stalled_stdin_write() {
        runtime().block_on(async {
            let (session, outgoing, inbound) = Session::new();
            let (stdout_tx, stdout_rx) = pipe();
            let io_task = nanocode_platform::spawn_task(drive_stdio(
                stdout_rx,
                StalledStdin,
                outgoing,
                inbound,
                true,
            ));

            // Queue a write that stalls on StalledStdin, then drop the last Session
            // without calling `session.close()` (as happens on startup timeout).
            session
                .notify("notifications/initialized", None)
                .expect("notify");
            nanocode_executor::yield_now().await;
            drop(session);

            io_task
                .await
                .expect("stdio task must exit when last session drops");
            stdout_tx.close();
        });
    }
}
