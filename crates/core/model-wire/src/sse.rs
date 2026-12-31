use nanocode_agent_core::{NanocodeError, Result};
use nanocode_http::layer::{Event, EventHook};

pub(crate) struct SseEvent {
    name: Option<String>,
    data: String,
}

impl SseEvent {
    pub(crate) fn data(&self) -> &str {
        &self.data
    }

    pub(crate) async fn observe(&self, hook: &mut Option<Box<dyn EventHook>>) -> Result<()> {
        let work = hook.as_mut().and_then(|hook| {
            hook.event(Event {
                name: self.name.as_deref(),
                data: &self.data,
            })
        });
        match work {
            Some(work) => work
                .await
                .map_err(|error| NanocodeError::InvalidRequest(error.to_string())),
            None => Ok(()),
        }
    }
}

#[derive(Default)]
pub(crate) struct SseDecoder {
    pending: Vec<u8>,
    name: Option<String>,
    data: Option<String>,
}

impl SseDecoder {
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        self.pending.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(end) = self.pending.iter().position(|byte| *byte == b'\n') {
            let mut line: Vec<u8> = self.pending.drain(..=end).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            self.line(&String::from_utf8_lossy(&line), &mut out);
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            let line = String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned();
            self.line(line.trim_end_matches(['\r', '\n']), &mut out);
        }
        self.line("", &mut out);
        out
    }

    fn line(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            let name = self.name.take();
            if let Some(data) = self.data.take() {
                out.push(SseEvent { name, data });
            }
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.name = Some(rest.strip_prefix(' ').unwrap_or(rest).to_owned());
        } else if let Some(rest) = line.strip_prefix("data:") {
            let rest = rest.strip_prefix(' ').unwrap_or(rest);
            match &mut self.data {
                Some(data) => {
                    data.push('\n');
                    data.push_str(rest);
                }
                None => self.data = Some(rest.to_owned()),
            }
        }
    }
}
