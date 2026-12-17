use super::{OutputSink, Redaction};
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
    Terminator,
}

impl Escape {
    const fn visible(&mut self, byte: u8) -> bool {
        *self = match (&*self, byte) {
            (Self::Terminator, b'\\') | (Self::String | Self::Terminator, 7) => Self::Text,
            (Self::String | Self::Terminator, 0x1b) => Self::Terminator,
            (Self::String | Self::Terminator, _) => Self::String,
            (_, 0x1b) => Self::Start,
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
