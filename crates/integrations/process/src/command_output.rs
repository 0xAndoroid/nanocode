use super::{OutputSink, Redaction, output::READ_BUFFER_LENGTH};
use nanocode_process_contracts::Redactor;

pub(super) struct CommandOutput {
    decoder: Redaction<String>,
    plain: Option<Plain>,
}

impl CommandOutput {
    pub(super) fn new(secrets: &Redactor, interactive: bool) -> Self {
        Self {
            decoder: Redaction::new(secrets, String::new()),
            plain: (!interactive).then(Plain::default),
        }
    }

    pub(super) fn flush_line(&mut self) -> &str {
        self.plain
            .as_mut()
            .map_or("", |plain| plain.lines("", true))
    }

    pub(super) fn chunk(&mut self, bytes: &[u8], live: Option<&dyn OutputSink>) -> &str {
        let Some(plain) = &mut self.plain else {
            return self.decoder.chunk(bytes);
        };
        let finished = bytes.is_empty();
        plain.clean.clear();
        for &byte in bytes {
            if plain.escape.visible(byte) {
                plain.clean.push(byte);
            }
        }
        if plain.clean.is_empty() && !finished {
            return "";
        }
        let text = self.decoder.chunk(&plain.clean);
        if let Some(sink) = live {
            sink.write(text.as_bytes());
        }
        plain.lines(text, finished)
    }
}

#[derive(Default)]
struct Plain {
    escape: Escape,
    clean: Vec<u8>,
    text: String,
    complete: usize,
    redraw: bool,
}

impl Plain {
    fn lines(&mut self, text: &str, finished: bool) -> &str {
        self.text.drain(..self.complete);
        self.complete = 0;
        for part in text.split_inclusive(['\r', '\n']) {
            let body = part.trim_end_matches(['\r', '\n']);
            if self.redraw && !body.is_empty() {
                self.text.truncate(self.complete);
            }
            self.text.push_str(body);
            self.redraw = part.ends_with('\r');
            if part.ends_with('\n') {
                self.text.push('\n');
                self.complete = self.text.len();
            } else {
                while self.text.len() - self.complete >= READ_BUFFER_LENGTH {
                    self.complete = self
                        .text
                        .ceil_char_boundary(self.complete + READ_BUFFER_LENGTH);
                }
            }
        }
        if finished {
            self.complete = self.text.len();
        }
        &self.text[..self.complete]
    }
}

#[derive(Default)]
enum Escape {
    #[default]
    Text,
    Start,
    Intermediate,
    Csi,
    String,
}

impl Escape {
    const fn visible(&mut self, byte: u8) -> bool {
        *self = match (&*self, byte) {
            (_, 0x1b) => Self::Start,
            (_, 0x18 | 0x1a) | (Self::String, 7) => Self::Text,
            (Self::String, byte) if byte != b'\n' => Self::String,
            (Self::Start, b'[') => Self::Csi,
            (Self::Start, b']' | b'P' | b'X' | b'^' | b'_') => Self::String,
            (Self::Start | Self::Intermediate, 0x20..=0x2f) => Self::Intermediate,
            (Self::Start | Self::Intermediate, 0x30..=0x7e) | (Self::Csi, 0x40..=0x7e) => {
                Self::Text
            }
            (Self::Csi, 0x20..=0x3f) => Self::Csi,
            _ => {
                *self = Self::Text;
                return true;
            }
        };
        false
    }
}
