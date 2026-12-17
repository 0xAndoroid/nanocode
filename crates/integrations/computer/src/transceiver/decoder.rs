use super::{
    EVENT_MAX_BYTES, MAX_UPDATES_PER_BATCH, SkydiveCommand, TransceiverError, decode_command, sim,
};

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Phase {
    #[default]
    Start,
    First,
    Next,
    Object,
    Separator,
    Newline,
    Line,
    WrapperEnd,
    Done,
    Failed,
}

#[derive(Default)]
pub struct StreamingCommandDecoder {
    phase: Phase,
    partial: Vec<u8>,
    depth: u32,
    quoted: bool,
    escaped: bool,
    array: bool,
    wrapped: bool,
    count: usize,
}

fn malformed() -> TransceiverError {
    TransceiverError::InvalidJson("Malformed or incomplete command stream".into())
}

fn wrapper(bytes: &[u8]) -> bool {
    let Some(rest) = bytes.strip_prefix(b"{") else {
        return false;
    };
    let Some(rest) = rest.trim_ascii_start().strip_prefix(br#""commands""#) else {
        return false;
    };
    rest.trim_ascii_start()
        .strip_prefix(b":")
        .is_some_and(|end| end.trim_ascii().is_empty())
}

impl StreamingCommandDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(
        &mut self,
        delta: &[u8],
        mut emit: impl FnMut(SkydiveCommand) -> Result<(), TransceiverError>,
    ) -> Result<(), TransceiverError> {
        let result = self.scan(delta, &mut emit);
        if result.is_err() {
            self.phase = Phase::Failed;
        }
        result
    }

    pub fn finish(self) -> Result<(), TransceiverError> {
        match self.phase {
            Phase::Done | Phase::Newline | Phase::Line => Ok(()),
            _ => Err(malformed()),
        }
    }

    fn scan(
        &mut self,
        delta: &[u8],
        emit: &mut impl FnMut(SkydiveCommand) -> Result<(), TransceiverError>,
    ) -> Result<(), TransceiverError> {
        let mut start = 0;
        for (index, &byte) in delta.iter().enumerate() {
            if self.phase != Phase::Object {
                self.boundary(byte)?;
                start = index;
                continue;
            }
            let bytes = self.partial.len() + index + 1 - start;
            if bytes > EVENT_MAX_BYTES && !sim::mutated(sim::Mutation::IgnoreStreamLimit) {
                return Err(TransceiverError::Oversized {
                    kind: "stream command",
                    bytes,
                    limit: EVENT_MAX_BYTES,
                });
            }
            if self.quoted {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.quoted = false;
                }
                continue;
            }
            match byte {
                b'"' => self.quoted = true,
                b'{' => self.depth += 1,
                b'[' if !self.array && self.count == 0 && self.depth == 1 => {
                    let prefix = delta.get(start..index).ok_or_else(malformed)?;
                    if self.start_wrapper(prefix) {
                        continue;
                    }
                }
                b'}' => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        let last = delta.get(start..=index).ok_or_else(malformed)?;
                        emit(self.complete(last)?)?;
                    }
                }
                _ => {}
            }
        }
        if self.phase == Phase::Object {
            self.partial
                .extend_from_slice(delta.get(start..).ok_or_else(malformed)?);
        }
        Ok(())
    }

    fn start_wrapper(&mut self, prefix: &[u8]) -> bool {
        let wrapped = if self.partial.is_empty() {
            wrapper(prefix)
        } else {
            let len = self.partial.len();
            self.partial.extend_from_slice(prefix);
            let matches = wrapper(&self.partial);
            self.partial.truncate(len);
            matches
        };
        if wrapped {
            self.array = true;
            self.wrapped = true;
            self.phase = Phase::First;
            self.partial.clear();
        }
        wrapped
    }

    fn boundary(&mut self, byte: u8) -> Result<(), TransceiverError> {
        self.phase = match (self.phase, byte) {
            (Phase::Failed, _) => return Err(malformed()),
            (Phase::Newline, b'\n') => Phase::Line,
            (phase, b' ' | b'\n' | b'\r' | b'\t') => phase,
            (Phase::Start, b'[') => {
                self.array = true;
                Phase::First
            }
            (Phase::First | Phase::Separator, b']') => {
                if self.wrapped {
                    Phase::WrapperEnd
                } else {
                    Phase::Done
                }
            }
            (Phase::WrapperEnd, b'}') => Phase::Done,
            (Phase::Separator, b',') => Phase::Next,
            (Phase::Start | Phase::First | Phase::Next | Phase::Line, b'{') => {
                if self.array && self.count >= MAX_UPDATES_PER_BATCH {
                    return Err(TransceiverError::InvalidEvent("Too many commands".into()));
                }
                self.depth = 1;
                Phase::Object
            }
            _ => return Err(malformed()),
        };
        Ok(())
    }

    fn complete(&mut self, last: &[u8]) -> Result<SkydiveCommand, TransceiverError> {
        let raw = if self.partial.is_empty() {
            last
        } else {
            self.partial.extend_from_slice(last);
            &self.partial
        };
        let value = serde_json::from_slice(raw)
            .map_err(|error| TransceiverError::InvalidJson(error.to_string()))?;
        let command = decode_command(&value)?;
        if matches!(command, SkydiveCommand::Unknown(_)) {
            return Err(TransceiverError::InvalidCommand(
                "Unsupported command".into(),
            ));
        }
        self.partial.clear();
        self.phase = if self.array {
            Phase::Separator
        } else {
            Phase::Newline
        };
        self.count += 1;
        Ok(command)
    }
}
