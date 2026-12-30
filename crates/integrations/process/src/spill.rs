use super::{CaptureText, command_output::CommandOutput};
use nanocode_io::{AsyncRead, AsyncReadExt};
use nanocode_process_contracts::{OutputCut, Redactor, Spill, SpilledOutput, format_size};
use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
};

const NOT_SAVED: &str = "Output truncated and not saved to disk.";

struct SpillFile {
    file: File,
    path: PathBuf,
    published: bool,
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        if !self.published
            && let Err(error) = std::fs::remove_file(&self.path)
            && error.kind() != io::ErrorKind::NotFound
        {
            nanocode_trace::debug!(%error, "could not remove unpublished spill");
        }
    }
}

pub(super) struct Unpublished {
    output: SpilledOutput,
    file: Option<SpillFile>,
}

impl Unpublished {
    pub(super) fn publish(self) -> SpilledOutput {
        if let Some(mut file) = self.file {
            file.published = true;
        }
        self.output
    }
}

impl std::ops::Deref for Unpublished {
    type Target = SpilledOutput;

    fn deref(&self) -> &SpilledOutput {
        &self.output
    }
}

pub(super) struct Preview {
    directory: PathBuf,
    text: String,
    mode: Mode,
    spill: Option<io::Result<SpillFile>>,
    notified: bool,
    allow_spill: bool,
    truncated: bool,
}

enum Mode {
    Bytes {
        limit: usize,
        cut: Option<OutputCut>,
    },
    Head {
        remaining: usize,
        sent: usize,
    },
    Tail {
        bytes: usize,
        lines: usize,
        total_lines: usize,
        current_line: usize,
        previous_line: usize,
    },
}

impl Preview {
    pub(super) const fn bytes(limit: usize, directory: PathBuf) -> Self {
        Self::new(Mode::Bytes { limit, cut: None }, directory)
    }

    pub(super) const fn head(remaining: usize, directory: PathBuf, allow_spill: bool) -> Self {
        Self::new(Mode::Head { remaining, sent: 0 }, directory).with_spill(allow_spill)
    }

    pub(super) const fn tail(bytes: usize, lines: usize, directory: PathBuf) -> Self {
        Self::new(
            Mode::Tail {
                bytes,
                lines,
                total_lines: 1,
                current_line: 0,
                previous_line: 0,
            },
            directory,
        )
    }

    const fn new(mode: Mode, directory: PathBuf) -> Self {
        Self {
            directory,
            text: String::new(),
            mode,
            spill: None,
            notified: false,
            allow_spill: true,
            truncated: false,
        }
    }

    pub(super) const fn with_spill(mut self, allow_spill: bool) -> Self {
        self.allow_spill = allow_spill;
        self
    }

    fn start_spill(directory: &Path, previous: &str) -> io::Result<SpillFile> {
        let path = directory.join(format!(
            "nanocode-output-{}.log",
            nanocode_platform::uuid_v4()
        ));
        let mut options = File::options();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut spill = SpillFile {
            file: options.open(&path)?,
            path,
            published: false,
        };
        spill.file.write_all(previous.as_bytes())?;
        Ok(spill)
    }

    pub(super) fn take_spill(&mut self) -> Option<Unpublished> {
        let Mode::Bytes { limit, ref mut cut } = self.mode else {
            return None;
        };
        let cut = cut.take()?;
        let (note, file) = match self.spill.take() {
            Some(spill) => match Self::saved(&spill) {
                saved @ Spill::Saved { .. } => (saved.to_string(), spill.ok()),
                failed @ Spill::Failed(_) => (failed.to_string(), None),
            },
            None => (NOT_SAVED.to_owned(), None),
        };
        *self =
            Self::bytes(limit, std::mem::take(&mut self.directory)).with_spill(self.allow_spill);
        Some(Unpublished {
            output: SpilledOutput { cut, note },
            file,
        })
    }

    pub(super) fn take(&mut self, finished: bool) -> String {
        let mut text = match self.mode {
            Mode::Bytes { .. } => return std::mem::take(&mut self.text),
            Mode::Head { ref mut sent, .. } => {
                if finished && *sent == 0 {
                    std::mem::take(&mut self.text)
                } else {
                    let delta = self.text[*sent..].to_owned();
                    *sent = self.text.len();
                    delta
                }
            }
            Mode::Tail {
                bytes,
                lines,
                total_lines,
                current_line,
                previous_line,
            } => {
                if !finished {
                    return String::new();
                }
                if !self.truncated {
                    return std::mem::take(&mut self.text);
                }
                let mut start = self.text.len();
                let mut count = 0;
                let mut byte_limit = false;
                for line in self.text.rsplit('\n').take(lines) {
                    let next = start - line.len() - usize::from(count != 0);
                    if self.text.len() - next > bytes {
                        byte_limit = true;
                        break;
                    }
                    count += 1;
                    start = next;
                }
                let mut output = if byte_limit && self.text.len() - start == 0 {
                    let line_size = if self.text.ends_with('\n') {
                        previous_line
                    } else {
                        current_line
                    };
                    let tail = &self.text[self.text.ceil_char_boundary(self.text.len() - bytes)..];
                    format!(
                        "{tail}\n\n[Showing last {} of line {} (line is {}). ",
                        format_size(tail.len()),
                        total_lines - count,
                        format_size(line_size)
                    )
                } else {
                    let limit = if byte_limit {
                        format!(" ({} limit)", format_size(bytes))
                    } else {
                        String::new()
                    };
                    format!(
                        "{}\n\n[Showing lines {}-{total_lines} of {total_lines}{limit}. ",
                        &self.text[start..],
                        total_lines - count + 1
                    )
                };
                self.note(&mut output);
                output.push(']');
                return output;
            }
        };
        if self.truncated && !self.notified {
            self.notified = true;
            text.push_str("\n\n");
            self.note(&mut text);
        }
        text
    }

    fn note(&mut self, text: &mut String) {
        if let Some(spill) = &mut self.spill {
            text.push_str(&Self::record(spill).to_string());
        } else {
            text.push_str(NOT_SAVED);
        }
    }

    fn record(spill: &mut io::Result<SpillFile>) -> Spill {
        let saved = Self::saved(spill);
        if let (Ok(spill), Spill::Saved { .. }) = (spill, &saved) {
            spill.published = true;
        }
        saved
    }

    fn saved(spill: &io::Result<SpillFile>) -> Spill {
        let spill = match spill {
            Ok(spill) => spill,
            Err(error) => return Spill::Failed(error.to_string()),
        };
        match spill.file.metadata() {
            Ok(metadata) => Spill::Saved {
                path: spill.path.clone(),
                bytes: metadata.len(),
            },
            Err(error) => Spill::Failed(error.to_string()),
        }
    }

    pub(super) fn finish(mut self, output: Option<&dyn super::OutputSink>) -> (String, bool) {
        if let (Some(spill), Some(output)) = (&mut self.spill, output) {
            output.spilled(Self::record(spill));
        }
        if self.truncated && !self.allow_spill {
            self.text.push_str("\n\n");
            self.text.push_str(NOT_SAVED);
        }
        (self.text, self.truncated)
    }
}

impl CaptureText for Preview {
    fn write(&mut self, text: &str) {
        let overflow = match &mut self.mode {
            Mode::Bytes { limit, cut } => {
                if cut.is_none() && self.text.len() + text.len() <= *limit {
                    self.text.push_str(text);
                    return;
                }
                let cut = cut.get_or_insert_with(|| {
                    let mut cut = OutputCut::new(*limit);
                    cut.write(&self.text);
                    cut
                });
                cut.write(text);
                text
            }
            Mode::Head { remaining, .. } => {
                let end = text
                    .char_indices()
                    .nth(*remaining)
                    .map_or(text.len(), |(i, _)| i);
                let (keep, rest) = text.split_at(end);
                self.text.push_str(keep);
                *remaining -= keep.chars().count();
                if rest.is_empty() {
                    return;
                }
                rest
            }
            Mode::Tail {
                bytes,
                lines,
                total_lines,
                current_line,
                previous_line,
            } => {
                for part in text.split_inclusive('\n') {
                    *current_line += part.len();
                    if part.ends_with('\n') {
                        *total_lines += 1;
                        *previous_line = *current_line - 1;
                        *current_line = 0;
                    }
                }
                if !self.truncated
                    && *total_lines <= *lines
                    && self.text.len() + text.len() <= *bytes
                {
                    self.text.push_str(text);
                    return;
                }
                text
            }
        };
        self.truncated = true;
        if self.allow_spill {
            let spill = self
                .spill
                .get_or_insert_with(|| Self::start_spill(&self.directory, &self.text));
            if let Ok(active) = spill
                && let Err(error) = active.file.write_all(overflow.as_bytes())
            {
                *spill = Err(error);
                self.notified = false;
            }
        }
        if matches!(self.mode, Mode::Bytes { .. }) {
            self.text = String::new();
        }
        if let Mode::Tail { bytes, .. } = self.mode {
            self.text.push_str(text);
            if self.text.len() > bytes.saturating_mul(2) {
                let start = self
                    .text
                    .floor_char_boundary(self.text.len().saturating_sub(bytes + 1));
                self.text.drain(..start);
            }
        }
    }
}

pub struct SpillOutput {
    preview: Preview,
    secrets: Redactor,
}

impl SpillOutput {
    #[must_use]
    pub fn new(context: &crate::SessionContext, limit: usize, secrets: &Redactor) -> Self {
        Self {
            preview: Preview::head(limit, context.temp_dir(), true),
            secrets: secrets.clone(),
        }
    }

    #[must_use]
    pub fn prepare_file(
        context: &crate::SessionContext,
        text: String,
        offset: usize,
    ) -> (String, Option<String>) {
        Self::prepare_file_with_spill(context, text, offset, true)
    }

    #[must_use]
    pub fn prepare_file_with_spill(
        context: &crate::SessionContext,
        mut text: String,
        offset: usize,
        allow_spill: bool,
    ) -> (String, Option<String>) {
        let Some(limit) = context.settings.tool_output_max_chars else {
            return (text, None);
        };
        super::output_redactor(context, &[]).text(&mut text);
        if !allow_spill && text.len().saturating_sub(offset) > limit {
            return (text, Some(NOT_SAVED.to_owned()));
        }
        let note = (offset == 0 && text.len() > limit).then(|| {
            Preview::record(&mut Preview::start_spill(&context.temp_dir(), &text)).to_string()
        });
        (text, note)
    }

    pub fn take(&mut self) -> String {
        self.preview.take(true)
    }

    pub async fn read_with_truncation(
        mut self,
        stdout: impl AsyncRead + Unpin,
        stderr: impl AsyncRead + Unpin,
    ) -> io::Result<(String, bool)> {
        self.drain(stdout, stderr).await?;
        Ok((self.take(), self.preview.spill.is_some()))
    }

    pub(super) async fn drain(
        &mut self,
        mut stdout: impl AsyncRead + Unpin,
        mut stderr: impl AsyncRead + Unpin,
    ) -> io::Result<()> {
        let mut out = [0; super::output::READ_BUFFER_LENGTH];
        let mut err = [0; super::output::READ_BUFFER_LENGTH];
        let mut out_text = CommandOutput::new(&self.secrets, false);
        let mut err_text = CommandOutput::new(&self.secrets, false);
        let (mut read_out, mut read_err) = (true, true);
        while read_out || read_err {
            nanocode_sync::select! {
                n = stdout.read(&mut out), if read_out => {
                    let n = n?;
                    self.preview.write(out_text.chunk(&out[..n], None));
                    read_out = n != 0;
                }
                n = stderr.read(&mut err), if read_err => {
                    let n = n?;
                    self.preview.write(err_text.chunk(&err[..n], None));
                    read_err = n != 0;
                }
            }
        }
        Ok(())
    }
}
