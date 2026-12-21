#![cfg(target_os = "macos")]

use std::fs::{self, File};
use std::process::{Command, Output, Stdio};

fn fixture(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("psh-blocking-{}-{name}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("f"), "one\ntwo\n").unwrap();
    fs::write(dir.join("outer"), "x outer\n").unwrap();
    dir
}

fn run(name: &str, script: &str) -> Output {
    let dir = fixture(name);
    let out = Command::new(env!("CARGO_BIN_EXE_nanocode-psh-shell"))
        .args(["-c", script])
        .stdin(File::open(dir.join("outer")).unwrap())
        .current_dir(&dir)
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    out
}

fn check(name: &str, script: &str, expected: &[u8]) {
    let out = run(name, script);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(out.stdout, expected, "{out:?}");
}

#[test]
fn grep_drains_read_ahead() {
    check("ahead", "{ read a; grep . /dev/stdin; } < f", b"two\n");
}

#[test]
fn aliases_share_one_offset() {
    check(
        "shared",
        "grep -h . /dev/stdin /dev/fd/0 < f",
        b"one\ntwo\n",
    );
}

#[test]
fn a_pattern_does_not_read_the_file() {
    check(
        "pattern",
        "echo /dev/stdin > pat; grep -F /dev/stdin < pat",
        b"/dev/stdin\n",
    );
}

#[test]
fn regular_files_are_not_devices() {
    check(
        "regular",
        "grep --devices=skip . /dev/stdin < f",
        b"one\ntwo\n",
    );
}

#[test]
fn write_only_stdin_never_reads_outer_stdin() {
    let out = run("write", "grep . /dev/stdin 0>g");
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    assert!(out.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Permission denied"),
        "{out:?}"
    );
}

#[test]
fn rg_uses_shell_stdin() {
    check(
        "rg",
        "echo 'x inner' > inner; rg --no-ignore-global x /dev/stdin < inner",
        b"x inner\n",
    );
}

#[test]
fn rg_parallel_roots_use_shell_stdin() {
    check(
        "roots",
        "echo 'x inner' > inner; rg --no-ignore-global -j4 x f /dev/stdin < inner",
        b"/dev/stdin:x inner\n",
    );
}

#[test]
fn numbered_file() {
    check("three", "exec 3<f; grep . /dev/fd/3", b"one\ntwo\n");
}

#[test]
fn closed_file() {
    let out = run("closed", "grep . /dev/fd/9 9<&-");
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Bad file descriptor"),
        "{out:?}"
    );
}

#[test]
fn pipe_stays_shared() {
    check("pipe", "cat f | { read a; grep . /dev/stdin; }", b"two\n");
}

#[test]
fn a_builtin_can_read_between_operands() {
    let dir = fixture("interleave");
    let big = b"line\n".repeat(psh_engine::util::IN_FLIGHT / 2);
    fs::write(dir.join("big"), &big).unwrap();
    let script = "exec 3<f 4<&3; grep -h . big /dev/fd/3 | { read first; read -u4 a; cat; }";
    let out = Command::new(env!("CARGO_BIN_EXE_nanocode-psh-shell"))
        .args(["-c", script])
        .current_dir(&dir)
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert!(out.status.success());
    assert_eq!(
        out.stdout.strip_prefix(&big[b"line\n".len()..]),
        Some(&b"two\n"[..])
    );
}

#[test]
fn timeout_leaves_the_next_operand_untouched() {
    let dir = fixture("timeout");
    let script = "exec 3<f; timeout 0.1 grep -h . - /dev/fd/3; echo $?; cat <&3";
    let mut child = Command::new(env!("CARGO_BIN_EXE_nanocode-psh-shell"))
        .args(["-c", script])
        .current_dir(&dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let _writer = child.stdin.take().unwrap();
    let out = child.wait_with_output().unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(out.stdout, b"124\none\ntwo\n");
}

#[test]
fn rg_attached_pattern_file_uses_redirected_stderr() {
    check(
        "attached",
        "echo two > pat; rg --no-ignore-global -f/dev/stderr f 2<pat",
        b"two\n",
    );
}

#[test]
fn rg_closed_root_cannot_reach_outer_stdin() {
    let out = run("rg-closed", "rg --no-ignore-global -j4 x f /dev/stdin 0<&-");
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    assert!(out.stdout.is_empty(), "{out:?}");
}

#[test]
fn proc_alias_stays_in_process() {
    check(
        "proc",
        "exec 3<f; read -u3 a; grep . /proc/self/fd/3",
        b"two\n",
    );
}

#[test]
fn proc_pattern_does_not_force_external_grep() {
    check(
        "proc-pattern",
        "echo /proc/self/status > f; exec 3<f; grep -F /proc/self/status /proc/self/fd/3; echo $?; cat <&3",
        b"/proc/self/status\n0\n",
    );
}

#[test]
fn proc_pattern_does_not_cache_external_grep() {
    check(
        "proc-cache",
        "echo /proc/self/status > f; exec 3<f; grep -F /proc/self/status f; grep -F status /proc/self/fd/3",
        b"/proc/self/status\n/proc/self/status\n",
    );
}
