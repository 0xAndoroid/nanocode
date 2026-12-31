use crate::fold::Synced;
use crate::prompts::{BASH, TOOL_OUTPUT_MAX_CHARS};
use crate::transcript::{HEAD, SEPARATOR, TAIL, render_items};
use nanocode_model_wire::types::ProviderKind;
use nanocode_sys::base64;
use nanocode_tool_contracts::{ToolContext, ToolInput, ToolOutputBody, ToolOutputContent};
use nanocode_tool_host::runtime::ToolRuntime;
use serde_json::{Value, json};

const HAND_BASH_OUTPUT_BYTES: usize = 50 * 1024;
const TRAILER_BYTES: usize = 1024;
const FETCH_PAGE_BYTES: usize = (HAND_BASH_OUTPUT_BYTES - TRAILER_BYTES) / 4 * 3;
const LINUX_ARGUMENT_BYTES_MAX: usize = 128 * 1024;
const SCRIPT_PAGE_BYTES: usize = LINUX_ARGUMENT_BYTES_MAX / 2;
const START: &str = "freehand start ";
const END: &str = "freehand end ";
const CUT: &str = "\nfreehand cut\n";
const STALE: &str = "freehand stale";
const TORN: &str = "freehand torn";
const TIMED_OUT: &str = "Command timed out after ";
const RECORD_SEPARATOR: char = '\u{1e}';

#[derive(Clone, Copy)]
pub(crate) struct Machine<'a> {
    pub(crate) runtime: &'a ToolRuntime,
    pub(crate) context: ToolContext<'a>,
    pub(crate) directory: &'a str,
}

enum Shell {
    Finished(String),
    TimedOut(String),
}

pub(crate) struct Command<'a> {
    pub(crate) script: &'a str,
    pub(crate) timeout_secs: u64,
    pub(crate) output_name: String,
}

pub(crate) enum Ran {
    Stale,
    Finished {
        shown: String,
        before: String,
        after: String,
    },
}

pub(crate) struct Fetched {
    pub(crate) bytes: Vec<u8>,
    pub(crate) sum: String,
}

struct Report {
    exit: String,
    shown: String,
    after: String,
}

pub(crate) fn transcript_path(directory: &str) -> String {
    format!("{directory}/transcript.json")
}

fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

fn quoted_pages(text: &str) -> Vec<String> {
    let mut pages = Vec::new();
    let mut page = String::new();
    for character in text.chars() {
        if page.len() + r"'\''".len() > SCRIPT_PAGE_BYTES {
            pages.push(format!("'{page}'"));
            page.clear();
        }
        match character {
            '\'' => page.push_str(r"'\''"),
            other => page.push(other),
        }
    }
    pages.push(format!("'{page}'"));
    pages
}

struct Install {
    pages: Vec<String>,
    keep_bytes: usize,
    total_bytes: usize,
}

fn size_of(sum: &str) -> Option<usize> {
    sum.split_whitespace().nth(1)?.parse().ok()
}

impl Install {
    fn plan(protocol: ProviderKind, items: &[Value], synced: Option<&Synced>) -> Option<Self> {
        if let Some(synced) = synced.filter(|synced| synced.canonical && synced.items > 0)
            && let Some(fresh) = items.get(synced.items..)
            && let Some(keep_bytes) =
                size_of(&synced.sum).and_then(|size| size.checked_sub(TAIL.len()))
        {
            if fresh.is_empty() {
                return None;
            }
            let delta = format!("{SEPARATOR}{}{TAIL}", render_items(protocol, fresh));
            return Some(Self {
                total_bytes: keep_bytes + delta.len(),
                pages: quoted_pages(&delta),
                keep_bytes,
            });
        }
        let whole = format!("{HEAD}{}{TAIL}", render_items(protocol, items));
        Some(Self {
            total_bytes: whole.len(),
            pages: quoted_pages(&whole),
            keep_bytes: 0,
        })
    }
}

impl Machine<'_> {
    fn preamble(&self) -> String {
        format!(
            "d={}; f=\"$d/transcript.json\"; sum() {{ {{ cksum < \"$1\"; }} 2>/dev/null; }}\n",
            quoted(self.directory)
        )
    }

    async fn shell(&self, script: String, timeout_secs: Option<u64>) -> Result<Shell, String> {
        let mut arguments = json!({ "command": &script });
        if let Some(timeout_secs) = timeout_secs {
            arguments["timeout"] = json!(timeout_secs);
        }
        let input =
            serde_json::value::to_raw_value(&arguments).map_err(|error| error.to_string())?;
        let output = self
            .runtime
            .execute_tool(BASH, ToolInput::Function(input), self.context)
            .await
            .map_err(|error| error.to_string())?;
        let text = match output.output {
            ToolOutputBody::Text(text) => text,
            ToolOutputBody::Content(parts) => parts
                .into_iter()
                .filter_map(|part| match part {
                    ToolOutputContent::InputText { text } => Some(text),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if output.success {
            Ok(Shell::Finished(text))
        } else if text
            .lines()
            .next_back()
            .is_some_and(|line| line.starts_with(TIMED_OUT))
        {
            Ok(Shell::TimedOut(text))
        } else {
            Err(text.replace(&script, "the command"))
        }
    }

    async fn finished(&self, script: String) -> Result<String, String> {
        match self.shell(script, None).await? {
            Shell::Finished(text) => Ok(text),
            Shell::TimedOut(text) => Err(text),
        }
    }

    fn guarded(&self, synced: Option<&Synced>, body: &str) -> String {
        let Some(synced) = synced else {
            return format!("{}{body}\n", self.preamble());
        };
        format!(
            "{}if [ \"$(sum \"$f\")\" != {} ]; then echo '{STALE}'; else\n{body}\nfi\n",
            self.preamble(),
            quoted(&synced.sum)
        )
    }

    async fn stage(&self, install: &mut Install, synced: Option<&Synced>) -> Result<bool, String> {
        let head = if install.keep_bytes > 0 {
            format!("head -c {} \"$f\" > \"$f.new\"", install.keep_bytes)
        } else {
            ": > \"$f.new\"".to_owned()
        };
        let last = install.pages.pop().unwrap_or_else(|| quoted(""));
        let mut first = format!("mkdir -p \"$d/log/outputs\" && {head} && ");
        for page in install.pages.drain(..) {
            let body = format!("{first}printf %s {page} >> \"$f.new\" && echo staged");
            if self
                .finished(self.guarded(synced, &body))
                .await?
                .contains(STALE)
            {
                return Ok(false);
            }
            first.clear();
        }
        install
            .pages
            .push(format!("{first}printf %s {last} >> \"$f.new\""));
        Ok(true)
    }

    fn report(output: &str) -> String {
        let half = TOOL_OUTPUT_MAX_CHARS / 2;
        format!(
            "swap() {{ tr '\\n\\036' '\\036\\n'; }}\n\
             n=$(($(wc -c < {output})))\n\
             if [ \"$n\" -le {TOOL_OUTPUT_MAX_CHARS} ]; then swap < {output}; else\n\
             head -c {half} {output} | swap; printf '{}'; tail -c {half} {output} | swap; fi\n\
             printf '\\n{END}%s %s %s\\n' \"$rc\" \"$n\" \"$(sum \"$f\")\"",
            CUT.replace('\n', "\\n")
        )
    }

    pub(crate) async fn run(
        &self,
        command: &Command<'_>,
        protocol: ProviderKind,
        items: &[Value],
        synced: Option<&Synced>,
    ) -> Result<Ran, String> {
        let install = match Install::plan(protocol, items, synced) {
            Some(mut install) => {
                if !self.stage(&mut install, synced).await? {
                    return Ok(Ran::Stale);
                }
                format!(
                    "{} && [ \"$(($(wc -c < \"$f.new\")))\" -eq {} ] && mv \"$f.new\" \"$f\"",
                    install.pages.concat(),
                    install.total_bytes
                )
            }
            None => "mkdir -p \"$d/log/outputs\"".to_owned(),
        };
        let output = format!("\"$d/log/outputs/{}\"", command.output_name);
        let body = format!(
            "if {install}; then\nprintf '{START}%s\\n' \"$(sum \"$f\")\"\n\
             FREEHAND_SESSION=\"$d\" bash -lc {} > {output} 2>&1 < /dev/null\nrc=$?\n{}\n\
             else echo '{TORN}'; fi",
            quoted(command.script),
            Self::report(&output)
        );
        let started = nanocode_platform::now();
        let (text, killed) = match self
            .shell(self.guarded(synced, &body), Some(command.timeout_secs))
            .await?
        {
            Shell::Finished(text) => (text, false),
            Shell::TimedOut(text) => {
                let report = format!("{}rc=killed\n{}", self.preamble(), Self::report(&output));
                let ended = self.finished(report).await?;
                let start = text.lines().find(|line| line.starts_with(START));
                (format!("{}\n{ended}", start.unwrap_or_default()), true)
            }
        };
        let elapsed_ms = nanocode_platform::elapsed(started).as_millis();
        if text.contains(STALE) && !text.contains(START) {
            return Ok(Ran::Stale);
        }
        let path = format!("{}/log/outputs/{}", self.directory, command.output_name);
        let (before, report) = parse_run(&text, &path)
            .ok_or_else(|| format!("bash returned no exit status: {}", text.trim()))?;
        let status = if killed {
            format!("[killed after {}s timeout]", command.timeout_secs)
        } else {
            let tenths = elapsed_ms.saturating_add(50) / 100;
            format!("[exit {}, {}.{}s]", report.exit, tenths / 10, tenths % 10)
        };
        let shown = if report.shown.trim().is_empty() {
            status
        } else {
            format!("{}\n{status}", report.shown.trim_end_matches('\n'))
        };
        Ok(Ran::Finished {
            shown,
            before,
            after: report.after,
        })
    }

    pub(crate) async fn fetch(&self, path: &str) -> Result<Fetched, String> {
        let path = quoted(path);
        let mut bytes = Vec::new();
        let mut first_sum: Option<String> = None;
        loop {
            let script = format!(
                "{}p={path}; if [ -f \"$p\" ]; then \
                 tail -c +{} \"$p\" | head -c {FETCH_PAGE_BYTES} | base64 | tr -d '\\n'; \
                 printf '\\n{END}%s\\n' \"$(sum \"$p\")\"; \
                 else echo 'freehand missing'; fi\n",
                self.preamble(),
                bytes.len() + 1
            );
            let text = self.finished(script).await?;
            let (page, sum) = text
                .rsplit_once(END)
                .ok_or_else(|| "the file does not exist or is not a regular file".to_owned())?;
            let sum = sum.trim().to_owned();
            let size = size_of(&sum).ok_or_else(|| format!("cksum reported {sum:?}"))?;
            if first_sum.get_or_insert_with(|| sum.clone()) != &sum {
                return Err("the file changed while it was read".to_owned());
            }
            let page = base64::STANDARD
                .decode(page.trim())
                .map_err(|error| error.to_string())?;
            if page.is_empty() && bytes.len() < size {
                return Err(format!("read {} of {size} bytes", bytes.len()));
            }
            bytes.extend_from_slice(&page);
            if bytes.len() >= size {
                return Ok(Fetched { bytes, sum });
            }
        }
    }
}

fn swapped(text: &str) -> String {
    text.chars()
        .map(|character| match character {
            '\n' => RECORD_SEPARATOR,
            RECORD_SEPARATOR => '\n',
            other => other,
        })
        .collect()
}

fn parse_run(text: &str, output_path: &str) -> Option<(String, Report)> {
    let (_, rest) = text.split_once(START)?;
    let (before, rest) = rest.split_once('\n')?;
    let (payload, end) = rest.rsplit_once(END)?;
    let payload = payload.strip_suffix('\n').unwrap_or(payload);
    let mut fields = end.trim().splitn(3, ' ');
    let exit = fields.next()?.to_owned();
    let bytes: usize = fields.next()?.parse().ok()?;
    let after = fields.next().unwrap_or_default().trim().to_owned();
    let shown = match payload.split_once(CUT) {
        Some((head, tail)) if bytes > TOOL_OUTPUT_MAX_CHARS => format!(
            "{}\n…[{} chars truncated; full output: {output_path}]…\n{}",
            swapped(head).trim_end_matches(char::REPLACEMENT_CHARACTER),
            bytes - TOOL_OUTPUT_MAX_CHARS,
            swapped(tail).trim_start_matches(char::REPLACEMENT_CHARACTER),
        ),
        _ => swapped(payload),
    };
    Some((before.trim().to_owned(), Report { exit, shown, after }))
}
