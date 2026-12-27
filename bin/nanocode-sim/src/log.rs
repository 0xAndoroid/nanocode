use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    fmt::Write as _,
};

use nanocode_trace::{
    Event, Level, Metadata, Subscriber,
    field::{Field, Visit},
    span::{Attributes, Id, Record},
    subscriber::Interest,
};

#[derive(Clone, Debug, PartialEq)]
pub enum SpanValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
}

#[derive(Clone, Debug)]
pub struct RecordedSpan {
    pub id: u64,
    pub name: &'static str,
    pub target: &'static str,
    pub fields: BTreeMap<String, SpanValue>,
    pub entries: u64,
}

impl RecordedSpan {
    pub fn u64(&self, key: &str) -> Option<u64> {
        match self.fields.get(key) {
            Some(SpanValue::U64(value)) => Some(*value),
            _ => None,
        }
    }

    pub fn f64(&self, key: &str) -> Option<f64> {
        match self.fields.get(key) {
            Some(SpanValue::F64(value)) => Some(*value),
            _ => None,
        }
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        match self.fields.get(key) {
            Some(SpanValue::Str(value)) => Some(value.as_str()),
            _ => None,
        }
    }
}

#[derive(Default)]
struct Capture {
    next_id: u64,
    spans: Vec<RecordedSpan>,
}

thread_local! {
    static CAPTURING: Cell<bool> = const { Cell::new(false) };
    static CAPTURE: RefCell<Capture> = RefCell::new(Capture::default());
}

struct CaptureReset;

impl Drop for CaptureReset {
    fn drop(&mut self) {
        CAPTURING.with(|active| active.set(false));
    }
}

pub fn capture_spans<T>(run: impl FnOnce() -> T) -> (T, Vec<RecordedSpan>) {
    CAPTURE.with(|capture| {
        let mut capture = capture.borrow_mut();
        capture.next_id = 1;
        capture.spans.clear();
    });
    CAPTURING.with(|active| active.set(true));
    let guard = CaptureReset;
    let output = run();
    drop(guard);
    let spans = CAPTURE.with(|capture| std::mem::take(&mut capture.borrow_mut().spans));
    (output, spans)
}

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let _ = write!(self.0, " {}={value:?}", field.name());
    }
}

struct SpanRecorder<'a>(&'a mut BTreeMap<String, SpanValue>);

impl Visit for SpanRecorder<'_> {
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0
            .insert(field.name().to_owned(), SpanValue::U64(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0
            .insert(field.name().to_owned(), SpanValue::I64(value));
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.0
            .insert(field.name().to_owned(), SpanValue::F64(value));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0
            .insert(field.name().to_owned(), SpanValue::Bool(value));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0
            .insert(field.name().to_owned(), SpanValue::Str(value.to_owned()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0
            .insert(field.name().to_owned(), SpanValue::Str(format!("{value:?}")));
    }
}

struct Printer {
    level: Option<Level>,
}

fn capture_candidate(metadata: &Metadata<'_>) -> bool {
    metadata.target() == "nanocode" && !metadata.is_event() && metadata.level() <= &Level::INFO
}

impl Subscriber for Printer {
    fn register_callsite(&self, metadata: &'static Metadata<'static>) -> Interest {
        if self.level.is_some_and(|level| metadata.level() <= &level) {
            return Interest::always();
        }
        if capture_candidate(metadata) {
            return Interest::sometimes();
        }
        Interest::never()
    }

    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        if self.level.is_some_and(|level| metadata.level() <= &level) {
            return true;
        }
        capture_candidate(metadata) && CAPTURING.with(Cell::get)
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        if CAPTURING.with(Cell::get) {
            let id = CAPTURE.with(|capture| {
                let mut capture = capture.borrow_mut();
                let id = capture.next_id.max(1);
                capture.next_id = id.saturating_add(1);
                let mut fields = BTreeMap::new();
                span.record(&mut SpanRecorder(&mut fields));
                capture.spans.push(RecordedSpan {
                    id,
                    name: span.metadata().name(),
                    target: span.metadata().target(),
                    fields,
                    entries: 0,
                });
                id
            });
            return Id::from_u64(id);
        }
        Id::from_u64(1)
    }

    fn record(&self, span: &Id, values: &Record<'_>) {
        if !CAPTURING.with(Cell::get) {
            return;
        }
        let target_id = span.into_u64();
        CAPTURE.with(|capture| {
            let mut capture = capture.borrow_mut();
            if let Some(recorded) = capture.spans.iter_mut().find(|entry| entry.id == target_id) {
                values.record(&mut SpanRecorder(&mut recorded.fields));
            }
        });
    }

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let Some(level) = self.level else {
            return;
        };
        if event.metadata().level() > &level {
            return;
        }
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        eprintln!(
            "LOG {} {}{}",
            event.metadata().level(),
            event.metadata().target(),
            fields.0
        );
    }

    fn enter(&self, span: &Id) {
        if !CAPTURING.with(Cell::get) {
            return;
        }
        let target_id = span.into_u64();
        CAPTURE.with(|capture| {
            let mut capture = capture.borrow_mut();
            if let Some(recorded) = capture.spans.iter_mut().find(|entry| entry.id == target_id) {
                recorded.entries = recorded.entries.saturating_add(1);
            }
        });
    }

    fn exit(&self, _span: &Id) {}
}

pub fn install() {
    let level = std::env::var("NANOCODE_SIM_LOG")
        .ok()
        .and_then(|level| level.parse::<Level>().ok());
    let _ = nanocode_trace::subscriber::set_global_default(Printer { level });
}
