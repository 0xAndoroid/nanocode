use std::{io::Read, sync::Arc};

use nanocode_process_contracts::{LastActivity, SpilledOutput};
use nanocode_sync::{Actor, Stopped};

use nanocode_io::{AsyncRead, AsyncReadExt};

use super::{
    CaptureText,
    command_output::CommandOutput,
    process::{Exit, Ready},
};

pub(super) const READ_BUFFER_LENGTH: usize = 8 * 1024;
pub(super) use nanocode_process_contracts::effective_token_limit;

pub(super) enum Chunk {
    Bounded(super::CapturedChunk),
    Text(String, usize),
    Spill(SpilledOutput, usize),
}

enum Buffer {
    Bounded(super::CapturedOutput, usize),
    Spilling(super::spill::Preview, usize),
}

impl Buffer {
    fn push(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        match self {
            Self::Bounded(captured, limit) => captured.push(text.as_bytes(), *limit),
            Self::Spilling(output, total) => {
                *total = total.saturating_add(text.len());
                output.write(text);
            }
        }
    }

    fn take(&mut self, finished: bool) -> Chunk {
        match self {
            Self::Bounded(captured, _) => Chunk::Bounded(captured.take()),
            Self::Spilling(output, total) => {
                let bytes = std::mem::take(total);
                match output.take_spill() {
                    Some(spill) => Chunk::Spill(spill, bytes),
                    None => Chunk::Text(output.take(finished), bytes),
                }
            }
        }
    }
}

struct State {
    buffer: Buffer,
    streams: [CommandOutput; 2],
}

impl State {
    fn flush_lines(&mut self) {
        for stream in &mut self.streams {
            self.buffer.push(stream.flush_line());
        }
    }
}

pub(super) struct Capture {
    owner: Actor<State>,
}

impl Capture {
    pub(super) fn new(
        limit: usize,
        take_limit: usize,
        spill: Option<super::spill::Preview>,
        secrets: &nanocode_process_contracts::Redactor,
        interactive: bool,
    ) -> std::io::Result<Self> {
        let buffer = match spill {
            Some(output) => Buffer::Spilling(output, 0),
            None => Buffer::Bounded(super::CapturedOutput::new(take_limit), limit),
        };
        let streams = std::array::from_fn(|_| CommandOutput::new(secrets, interactive));
        Ok(Self {
            owner: Actor::spawn(State { buffer, streams })?,
        })
    }

    pub(super) fn senders(&self) -> [Sender; 2] {
        std::array::from_fn(|stream| Sender {
            owner: self.owner.clone(),
            stream,
        })
    }

    pub(super) async fn push(&self, text: String) -> Result<(), Stopped> {
        self.owner
            .run(move |state| {
                Box::pin(async move {
                    state.flush_lines();
                    state.buffer.push(&text);
                })
            })
            .await
    }

    pub(super) async fn take(&self, finished: bool) -> Result<Chunk, Stopped> {
        self.owner
            .run(move |state| {
                Box::pin(async move {
                    state.flush_lines();
                    state.buffer.take(finished)
                })
            })
            .await
    }
}

pub(super) struct Sender {
    owner: Actor<State>,
    stream: usize,
}

impl Sender {
    async fn send(&mut self, bytes: &[u8]) -> Result<(), Stopped> {
        let stream = self.stream;
        let bytes = bytes.to_owned();
        self.owner
            .run(move |state| {
                Box::pin(async move {
                    let text = state.streams[stream].chunk(&bytes, None);
                    state.buffer.push(text);
                })
            })
            .await
    }
}

#[cfg(unix)]
static OPEN: std::sync::LazyLock<nanocode_sync::Atom<Vec<Arc<std::os::fd::OwnedFd>>>> =
    std::sync::LazyLock::new(nanocode_sync::Atom::default);

pub(super) struct Open(#[cfg(unix)] Option<Arc<std::os::fd::OwnedFd>>);

impl Open {
    #[cfg(unix)]
    pub(super) fn new(pipe: &impl std::os::fd::AsFd) -> Self {
        let output = pipe.as_fd().try_clone_to_owned().ok().map(Arc::new);
        if let Some(output) = &output {
            OPEN.update(|open| open.push(Arc::clone(output)));
        }
        Self(output)
    }

    #[cfg(not(unix))]
    pub(super) const fn new<P>(_: &P) -> Self {
        Self()
    }

    pub(super) const fn none() -> Self {
        Self(
            #[cfg(unix)]
            None,
        )
    }
}

#[cfg(unix)]
impl Drop for Open {
    fn drop(&mut self) {
        if let Some(output) = self.0.take() {
            OPEN.update(|open| open.retain(|other| !Arc::ptr_eq(other, &output)));
        }
    }
}

#[cfg(unix)]
pub(super) fn open() -> Vec<Arc<std::os::fd::OwnedFd>> {
    OPEN.read(Vec::clone)
}

pub(super) async fn discard(mut pipe: impl AsyncRead + Unpin, _open: Open) {
    let _ = nanocode_io::copy(&mut pipe, &mut nanocode_io::sink()).await;
}

pub(super) async fn drain<P: AsyncRead + Ready + Unpin + Send + 'static>(
    pipe: Option<P>,
    mut chunks: Sender,
    activity: Arc<LastActivity>,
    exited: Arc<Exit>,
) {
    if let Some(pipe) = pipe {
        read_pipe(pipe, &mut chunks, &activity, &exited).await;
        if chunks.send(&[]).await.is_err() {
            exited.lost();
        }
    }
}

async fn read_pipe<P: AsyncRead + Ready + Unpin + Send + 'static>(
    mut pipe: P,
    chunks: &mut Sender,
    activity: &LastActivity,
    exited: &Exit,
) {
    let open = pipe.open();
    let mut buffer = [0_u8; READ_BUFFER_LENGTH];
    loop {
        let read = nanocode_sync::select! {
            () = exited.output_end() => break,
            read = pipe.read(&mut buffer) => read,
        };
        match read {
            Ok(0) => return,
            Ok(length) => {
                activity.touch();
                if chunks.send(&buffer[..length]).await.is_err() {
                    return;
                }
            }
            Err(error) => {
                exited.lost();
                let _ = chunks
                    .send(format!("failed to read command output: {error}").as_bytes())
                    .await;
                return;
            }
        }
    }
    loop {
        match pipe.ready(&mut buffer) {
            Ok(Some(0)) => return,
            Err(_) => {
                exited.lost();
                return;
            }
            Ok(Some(length)) => {
                activity.touch();
                if chunks.send(&buffer[..length]).await.is_err() {
                    return;
                }
            }
            Ok(None) => {
                drop(nanocode_platform::spawn_task(discard(pipe, open)));
                return;
            }
        }
    }
}

pub(super) fn drain_blocking(
    mut pipe: std::fs::File,
    mut chunks: Sender,
    activity: Arc<LastActivity>,
    exited: Arc<Exit>,
) -> nanocode_executor::JoinHandle<()> {
    nanocode_platform::spawn_blocking(move || {
        let _open = Open::new(&pipe);
        let mut buffer = [0_u8; READ_BUFFER_LENGTH];
        loop {
            match pipe.read(&mut buffer) {
                Ok(0) => break,
                Ok(length) => {
                    activity.touch();
                    if nanocode_sync::block_on(chunks.send(&buffer[..length])).is_err() {
                        return;
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}

                #[cfg(unix)]
                Err(error) if error.raw_os_error() == Some(nanocode_sys::libc::EIO) => break,
                Err(_) => {
                    exited.lost();
                    break;
                }
            }
        }
        if nanocode_sync::block_on(chunks.send(&[])).is_err() {
            exited.lost();
        }
    })
}
