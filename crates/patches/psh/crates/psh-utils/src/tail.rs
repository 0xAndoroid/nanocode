//! `tail`: the last lines or bytes, GNU options (`-n [+]N`, `-c [+]N`, `-f`, `-F`,
//! `--follow[=name|descriptor]`, `--retry`, `-s`, `--pid`, `-q`, `-v`, `-z`), the old
//! `-N`/`+N` forms and BSD's `-r` (reverse).

use std::io::{self, SeekFrom};
use std::num::NonZeroU32;
use std::time::Duration;

use psh_engine::host::FileKind;
use psh_engine::util::{UtilCtx, UtilFile};

use crate::common::{self, Input};
use crate::opts::{Parsed, Spec, both, flag, long};

pub const SPEC: Spec = Spec {
    name: "tail",
    opts: &[
        both('n', "lines").value(),
        both('c', "bytes").value(),
        flag('f'),
        long("follow").optional(),
        flag('F'),
        long("retry"),
        both('s', "sleep-interval").value(),
        long("pid").value(),
        both('q', "quiet"),
        long("silent"),
        both('v', "verbose"),
        both('z', "zero-terminated"),
        flag('r'),
    ],
    posix_order: false,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Amount {
    LastLines(u64),
    FromLine(u64),
    LastBytes(u64),
    FromByte(u64),
}

/// `-5`, `+5`, `-5c`, `+5c`, `-5r` (obsolete forms, first argument only) as options.
fn rewrite_obsolete(argv: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut out = argv.to_vec();
    let Some(a) = argv.get(1) else { return out };
    if a.len() < 2 || !(a[0] == b'-' || a[0] == b'+') || !a[1].is_ascii_digit() {
        return out;
    }
    let digits = a[1..].iter().take_while(|b| b.is_ascii_digit()).count();
    let num = &a[1..1 + digits];
    let rest = &a[1 + digits..];
    let mut value = Vec::new();
    if a[0] == b'+' {
        value.push(b'+');
    }
    value.extend_from_slice(num);
    let mut new = match rest {
        b"" | b"l" => vec![b"-n".to_vec(), value],
        b"c" => vec![b"-c".to_vec(), value],
        b"f" => vec![b"-n".to_vec(), value, b"-f".to_vec()],
        b"r" => vec![b"-n".to_vec(), value, b"-r".to_vec()],
        _ => return out,
    };
    out.splice(1..2, new.drain(..));
    out
}

struct Options {
    amount: Amount,
    quiet: bool,
    verbose: bool,
    delim: u8,
    follow: bool,
    reverse: bool,
    interval: Duration,
    pids: Vec<Option<NonZeroU32>>,
}

fn parse_amount(key: &str, value: &[u8]) -> Option<Amount> {
    let (from, num) = match value.strip_prefix(b"+") {
        Some(n) => (true, n),
        None => (false, value.strip_prefix(b"-").unwrap_or(value)),
    };
    let n = common::parse_count(num)?;
    Some(match (key, from) {
        ("lines", false) => Amount::LastLines(n),
        ("lines", true) => Amount::FromLine(n),
        (_, false) => Amount::LastBytes(n),
        (_, true) => Amount::FromByte(n),
    })
}

async fn options(ctx: &mut UtilCtx<'_>, parsed: &Parsed) -> Result<Options, i32> {
    let mut opts = Options {
        amount: Amount::LastLines(10),
        quiet: false,
        verbose: false,
        delim: b'\n',
        follow: false,
        reverse: false,
        interval: Duration::from_secs(1),
        pids: Vec::new(),
    };
    let mut explicit = false;
    for (key, value) in parsed.iter(&SPEC) {
        let value = value.unwrap_or_default();
        match key.as_str() {
            "lines" | "bytes" => {
                explicit = true;
                let Some(amount) = parse_amount(&key, value) else {
                    let msg = format!("invalid number of {key}: {}", common::quote(ctx, value));
                    ctx.error(&msg).await;
                    return Err(1);
                };
                opts.amount = amount;
            }
            "f" | "follow" | "F" => opts.follow = true,
            "sleep-interval" => match common::parse_duration(value) {
                Some(d) if d.is_finite() => opts.interval = Duration::from_secs_f64(d),
                _ => {
                    let msg = format!("invalid number of seconds: {}", common::quote(ctx, value));
                    ctx.error(&msg).await;
                    return Err(1);
                }
            },
            "pid" => {
                let pid = std::str::from_utf8(value)
                    .ok()
                    .and_then(|s| s.trim_ascii_start().parse::<u32>().ok())
                    .filter(|&pid| i32::try_from(pid).is_ok());
                let Some(pid) = pid else {
                    ctx.error(&format!("invalid PID: {}", common::quote(ctx, value)))
                        .await;
                    return Err(1);
                };
                opts.pids.push(NonZeroU32::new(pid));
            }
            "quiet" | "silent" => (opts.quiet, opts.verbose) = (true, false),
            "verbose" => (opts.quiet, opts.verbose) = (false, true),
            "zero-terminated" => opts.delim = 0,
            "r" => opts.reverse = true,
            _ => {}
        }
    }
    if opts.reverse && !explicit {
        opts.amount = Amount::FromLine(1);
    }
    Ok(opts)
}

pub async fn run(ctx: &mut UtilCtx<'_>, argv: &[Vec<u8>]) -> i32 {
    let argv = rewrite_obsolete(argv);
    let parsed = match common::parse(ctx, &SPEC, &argv).await {
        Ok(p) => p,
        Err(st) => return st,
    };
    let opts = match options(ctx, &parsed).await {
        Ok(opts) => opts,
        Err(st) => return st,
    };
    let files = common::operands_or_stdin(&parsed);
    let nothing =
        !opts.follow && matches!(opts.amount, Amount::LastLines(0) | Amount::LastBytes(0));
    let headers = (opts.verbose || (files.len() > 1 && !opts.quiet)) && !nothing;
    let mut status = 0;
    let mut followed = Vec::new();
    for (i, name) in files.iter().enumerate() {
        let input = match Input::open(ctx, name).await {
            Ok(i) => i,
            Err(e) => {
                ctx.error(&format!(
                    "cannot open '{}' for reading: {}",
                    String::from_utf8_lossy(name),
                    psh_engine::host::error_text(&e)
                ))
                .await;
                status = 1;
                continue;
            }
        };
        let amount = seek_from_byte(&input, &opts);
        let (data, size) = match initial_data(ctx, &input, &opts).await {
            Ok(data) => data,
            Err(e) => {
                common::file_error(ctx, name, &e).await;
                status = 1;
                continue;
            }
        };
        if headers && let Err(e) = write_header(ctx, name, i > 0).await {
            return common::write_failed(ctx, &e).await;
        }
        let start = start_of(&data, amount, opts.delim);
        let out = if opts.reverse {
            reverse_lines(&data[start..], opts.delim)
        } else {
            data[start..].to_vec()
        };
        if let Err(e) = ctx.write(&out).await {
            return common::write_failed(ctx, &e).await;
        }
        if opts.follow
            && name != b"-"
            && matches!(
                ctx.stat(name, true).await,
                Ok(m) if matches!(m.kind, FileKind::File | FileKind::CharDevice)
            )
        {
            followed.push((name.clone(), size));
        }
    }
    if !followed.is_empty()
        && let Err(e) = follow_files(ctx, &mut followed, headers, &opts).await
    {
        return common::write_failed(ctx, &e).await;
    }
    status
}

fn seek_from_byte(input: &Input, opts: &Options) -> Amount {
    if !opts.follow
        && let (Amount::FromByte(n), Input::File(file)) = (opts.amount, input)
        && n > 1
        && let Some((_, _, len)) = file.identity()
        && let Some(Ok(0)) = file.seek(SeekFrom::Current(0))
        && let Some(Ok(skipped)) = file.seek(SeekFrom::Start((n - 1).min(len)))
    {
        return Amount::FromByte(n.saturating_sub(skipped));
    }
    opts.amount
}

async fn initial_data(
    ctx: &mut UtilCtx<'_>,
    input: &Input,
    opts: &Options,
) -> io::Result<(Vec<u8>, usize)> {
    if let Input::File(file) = input
        && let Some(last) = read_last(file, opts.amount, opts.delim).await
    {
        return last;
    }
    let mut data = Vec::new();
    input.read_to_end(ctx, &mut data, &ctx.held()).await?;
    let size = data.len();
    Ok((data, size))
}

async fn write_header(ctx: &mut UtilCtx<'_>, name: &[u8], separated: bool) -> io::Result<()> {
    let shown = if name == b"-" {
        "standard input".into()
    } else {
        String::from_utf8_lossy(name)
    };
    let sep = if separated { "\n" } else { "" };
    ctx.write(format!("{sep}==> {shown} <==\n").as_bytes())
        .await
}

async fn follow_files(
    ctx: &mut UtilCtx<'_>,
    followed: &mut [(Vec<u8>, usize)],
    headers: bool,
    opts: &Options,
) -> io::Result<()> {
    ctx.flush().await?;
    let mut last_shown = (followed.len() == 1).then_some(0);
    loop {
        let writers_done = !opts.pids.is_empty()
            && opts
                .pids
                .iter()
                .all(|&pid| pid.is_some_and(|pid| !ctx.process_is_alive(pid)));
        if !writers_done {
            ctx.sleep(opts.interval).await;
        }
        ctx.check().await;
        for (i, (name, done)) in followed.iter_mut().enumerate() {
            let Ok(input) = Input::open(ctx, name).await else {
                continue;
            };
            let mut data = Vec::new();
            if input
                .read_to_end(ctx, &mut data, &ctx.held())
                .await
                .is_err()
            {
                continue;
            }
            let from = if data.len() < *done { 0 } else { *done };
            if data.len() > from {
                if headers && last_shown != Some(i) {
                    write_header(ctx, name, true).await?;
                    last_shown = Some(i);
                }
                ctx.write(&data[from..]).await?;
                ctx.flush().await?;
            }
            *done = data.len();
        }
        if writers_done {
            return Ok(());
        }
    }
}

async fn read_last(
    file: &UtilFile,
    amount: Amount,
    delim: u8,
) -> Option<io::Result<(Vec<u8>, usize)>> {
    let want = match amount {
        Amount::LastLines(n) | Amount::LastBytes(n) => n,
        Amount::FromLine(_) | Amount::FromByte(_) => return None,
    };
    if file.kind() != Some(FileKind::File) {
        return None;
    }
    let Ok(len) = file.seek(SeekFrom::End(0))? else {
        return None;
    };
    let mut from = len;
    let mut data = Vec::new();
    loop {
        let next = match amount {
            Amount::LastBytes(n) => len.saturating_sub(n),
            _ => from.saturating_sub((len - from).max(64 * 1024)),
        };
        if let Err(e) = file.seek(SeekFrom::Start(next))? {
            return Some(Err(e));
        }
        let mut chunk = vec![0u8; (from - next) as usize];
        let mut got = 0;
        while got < chunk.len() {
            match file.read(&mut chunk[got..]).await {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) => return Some(Err(e)),
            }
        }
        if got < chunk.len() {
            return match file.seek(SeekFrom::Start(0))? {
                Ok(_) => None,
                Err(e) => Some(Err(e)),
            };
        }
        chunk.extend_from_slice(&data);
        data = chunk;
        from = next;
        if from == 0
            || matches!(amount, Amount::LastBytes(_))
            || memchr::memchr_iter(delim, &data).count() as u64 > want
        {
            return Some(Ok((data, len as usize)));
        }
    }
}

/// Where the output starts.
fn start_of(data: &[u8], amount: Amount, delim: u8) -> usize {
    match amount {
        Amount::LastBytes(n) => data.len().saturating_sub(n as usize),
        Amount::FromByte(n) => (n.saturating_sub(1) as usize).min(data.len()),
        Amount::LastLines(n) => crate::head::cut_last_lines(data, n, delim),
        Amount::FromLine(n) => {
            // Line n (1-based; 0 counts as 1) starts after n-1 delimiters.
            let mut need = n.saturating_sub(1);
            if need == 0 {
                return 0;
            }
            for (i, &b) in data.iter().enumerate() {
                if b == delim {
                    need -= 1;
                    if need == 0 {
                        return i + 1;
                    }
                }
            }
            data.len()
        }
    }
}

/// BSD `tail -r`: the lines in reverse order (a last line without a delimiter gets one).
fn reverse_lines(data: &[u8], delim: u8) -> Vec<u8> {
    let mut lines: Vec<&[u8]> = data.split_inclusive(|&b| b == delim).collect();
    lines.reverse();
    let mut out = Vec::with_capacity(data.len() + 1);
    for l in lines {
        out.extend_from_slice(l);
        if l.last() != Some(&delim) {
            out.push(delim);
        }
    }
    out
}
