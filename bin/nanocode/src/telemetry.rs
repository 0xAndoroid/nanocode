use std::time::Instant;

use nanocode_observability::{METRICS_TARGET, SpanContext, TUI_TARGET};
use nanocode_trace::{Level, Span, field::Empty};
use nanocode_tui::input::{Event, KeyCode, KeyModifiers, MouseEventKind};

pub use crate::turn_spans::TurnSpans;

pub fn input_span(event: &Event) -> Span {
    let action = match event {
        Event::Key(key) => match key.code {
            KeyCode::Char(character) if key.modifiers.contains(KeyModifiers::CONTROL) => {
                match character {
                    'c' => "clear_stop_or_exit",
                    'z' => "suspend",
                    'd' => "delete_or_exit",
                    'p' => "model_picker",
                    's' => "thinking_dial",
                    'o' => "full_detail",
                    't' => "cycle_thinking",
                    'x' => "agent_list",
                    'r' => "recent_prompts",
                    'g' => "external_editor",
                    'l' => "redraw",
                    'v' => "paste_image",
                    _ => "control_key",
                }
            }
            KeyCode::Char(_) => "text",
            KeyCode::Enter => "submit",
            KeyCode::Esc => "escape",
            KeyCode::Tab | KeyCode::BackTab => "tab",
            KeyCode::PageUp => "page_up",
            KeyCode::PageDown => "page_down",
            KeyCode::Home => "home",
            KeyCode::End => "end",
            KeyCode::F(1) => "help",
            KeyCode::F(2) => "agent_focus",
            KeyCode::Up => "up",
            KeyCode::Down => "down",
            KeyCode::Left => "left",
            KeyCode::Right => "right",
            KeyCode::Backspace | KeyCode::Delete => "delete",
            _ => "key",
        },
        Event::Mouse(mouse) => match mouse.kind {
            MouseEventKind::ScrollUp => "scroll_up",
            MouseEventKind::ScrollDown => "scroll_down",
            MouseEventKind::Down(_) => "pane_click",
            MouseEventKind::Drag(_) => "select",
            MouseEventKind::Up(_) => "release",
            _ => "mouse",
        },
        Event::Resize(..) => "resize",
        Event::Paste(_) => "paste",
        Event::FocusGained => "focus_gained",
        Event::FocusLost => "focus_lost",
        Event::ColorScheme(_) => "color_scheme",
    };
    nanocode_trace::info_span!(target: TUI_TARGET, "nc.input", input.action = action, input.redraw = Empty, session.id = Empty)
}

pub struct FrameMetrics {
    enabled: bool,
    input: Option<Instant>,
    stream: Option<Instant>,
    resize: Option<Instant>,
    input_context: Option<SpanContext>,
}

impl FrameMetrics {
    pub fn new() -> Self {
        Self {
            enabled: nanocode_trace::enabled!(target: METRICS_TARGET, Level::INFO),
            input: None,
            stream: None,
            resize: None,
            input_context: None,
        }
    }

    pub fn wakeup(&self) {
        if self.enabled {
            nanocode_trace::event!(target: METRICS_TARGET, Level::INFO, { monotonic_counter.nc.loop.wakeups = 1_u64 });
        }
    }

    pub fn input(&mut self, resize: bool, span: &Span) {
        if self.enabled {
            let now = Instant::now();
            self.input.get_or_insert(now);
            self.input_context
                .get_or_insert_with(|| nanocode_observability::span_context(span));
            if resize {
                self.resize.get_or_insert(now);
                nanocode_trace::event!(target: METRICS_TARGET, Level::INFO, { monotonic_counter.nc.resize.events = 1_u64 });
            }
        }
    }

    pub fn stream(&mut self) {
        if self.enabled {
            self.stream.get_or_insert_with(Instant::now);
        }
    }

    pub fn frame(&mut self, session: Option<&str>) -> Span {
        let span = nanocode_trace::info_span!(target: TUI_TARGET, "nc.frame", session.id = session, frame.input = self.input.is_some(), frame.stream = self.stream.is_some(), frame.resize = self.resize.is_some(), frame.input_ms = Empty, frame.stream_ms = Empty, frame.resize_ms = Empty, thread.cpu_ns = Empty, otel.status_code = Empty);
        if let Some(context) = self.input_context.take() {
            nanocode_observability::add_link(&span, context);
        }
        span
    }

    pub fn begin(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    pub fn presented(&mut self, started: Option<Instant>, span: &Span) {
        let Some(started) = started else {
            return;
        };
        let now = Instant::now();
        nanocode_trace::event!(target: METRICS_TARGET, Level::INFO, {
            histogram.nc.frame.duration_ms = millis(started, now),
            monotonic_counter.nc.frames = 1_u64,
        });
        if let Some(at) = self.input.take() {
            let latency = millis(at, now);
            span.record("frame.input_ms", latency);
            nanocode_trace::event!(target: METRICS_TARGET, Level::INFO, { histogram.nc.input_to_frame_ms = latency });
        }
        if let Some(at) = self.stream.take() {
            let latency = millis(at, now);
            span.record("frame.stream_ms", latency);
            nanocode_trace::event!(target: METRICS_TARGET, Level::INFO, { histogram.nc.stream_to_frame_ms = latency });
        }
        if let Some(at) = self.resize.take() {
            let latency = millis(at, now);
            span.record("frame.resize_ms", latency);
            nanocode_trace::event!(target: METRICS_TARGET, Level::INFO, { histogram.nc.resize_to_frame_ms = latency });
        }
    }
}

pub fn frame_cpu(span: &Span) -> Option<u64> {
    if span.is_disabled() {
        None
    } else {
        thread_cpu_ns()
    }
}

pub fn record_frame_cpu(span: &Span, started: Option<u64>) {
    if let (Some(started), Some(finished)) = (started, thread_cpu_ns()) {
        span.record("thread.cpu_ns", finished.saturating_sub(started));
    }
}

#[cfg(unix)]
fn thread_cpu_ns() -> Option<u64> {
    let time = nanocode_platform::unix::thread_cpu_time().ok()?;
    u64::try_from(time.as_nanos()).ok()
}

#[cfg(not(unix))]
const fn thread_cpu_ns() -> Option<u64> {
    None
}

fn millis(from: Instant, to: Instant) -> f64 {
    to.duration_since(from).as_secs_f64() * 1_000.0
}
