//! A path that names one of the shell's descriptors (`/dev/stdin`, `/dev/fd/N`,
//! `/proc/self/fd/N`) reopens a regular file at offset 0 with fresh flags on Linux
//! and Android, and shares the open file description on Darwin (matching `fdescfs`
//! `/dev/fd/N` semantics, with `/proc/self/fd/N` aliased by the engine); a pipe is
//! shared on every platform.

use std::process::Command;

const REOPENS_REGULAR_FILE: bool = cfg!(any(target_os = "linux", target_os = "android"));

fn sh(name: &str, src: &str) -> String {
    let dir = std::env::temp_dir().join(format!("psh-bp-devfd-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("f"), "one\ntwo\nthree\nfour\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nanocode-psh-shell"))
        .arg("-c")
        .arg(src)
        .current_dir(&dir)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn a_redirection_from_dev_stdin_starts_the_file_over() {
    let expected = if REOPENS_REGULAR_FILE {
        "one/one/two\n"
    } else {
        "one/two/three\n"
    };
    for path in ["/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"] {
        let src = format!("{{ read a; read b < {path}; read c; echo \"$a/$b/$c\"; }} < f");
        assert_eq!(sh("redir", &src), expected, "{path}");
    }
    assert_eq!(
        sh(
            "fd3",
            "exec 3< f; read -u3 a; read b < /dev/fd/3; echo \"$a/$b\""
        ),
        if REOPENS_REGULAR_FILE {
            "one/one\n"
        } else {
            "one/two\n"
        }
    );
}

#[test]
fn a_utility_opening_dev_stdin_reads_the_whole_file() {
    let expected_all = if REOPENS_REGULAR_FILE {
        "one\ntwo\nthree\nfour\n"
    } else {
        "two\nthree\nfour\n"
    };
    assert_eq!(sh("cat", "{ read a; cat /dev/stdin; } < f"), expected_all);
    assert_eq!(
        sh(
            "head",
            "{ read a; head -1 /dev/stdin; read b; echo \"$b\"; } < f"
        ),
        if REOPENS_REGULAR_FILE {
            "one\ntwo\n"
        } else {
            "two\nthree\n"
        }
    );
}

#[test]
fn a_pipe_is_shared() {
    for path in ["/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"] {
        let src = format!("printf 'one\\ntwo\\n' | {{ read a; read b < {path}; echo \"$a/$b\"; }}");
        assert_eq!(sh("pipe", &src), "one/two\n", "{path}");
    }
}

#[test]
fn writing_to_dev_stdout_truncates_or_appends_the_file() {
    let expected_trunc = if REOPENS_REGULAR_FILE {
        "b\n"
    } else {
        "aaaa\nb\n"
    };
    for path in ["/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"] {
        let src = format!("{{ echo aaaa; echo b > {path}; }} > g; cat g");
        assert_eq!(sh("trunc", &src), expected_trunc, "{path}");
    }
    for path in ["/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"] {
        let src = format!("{{ echo aaaa; echo b >> {path}; }} > g; cat g");
        assert_eq!(sh("append", &src), "aaaa\nb\n", "{path}");
    }
}
