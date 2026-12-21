#![cfg(unix)]

use std::ffi::OsString;
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn is_alive(pid: i32) -> bool {
    match nanocode_sys::unix::signal_process(pid, 0) {
        Ok(()) => true,
        Err(error) => error.raw_os_error() != Some(nanocode_sys::libc::ESRCH),
    }
}

#[test]
fn warm_worker_child_entry() {
    if std::env::var_os("PSH_WARM_TEST_CHILD").is_none() {
        return;
    }
    let code = psh::run(vec![OsString::from("--warm")]);
    std::process::exit(if code == std::process::ExitCode::SUCCESS {
        0
    } else {
        1
    });
}

#[test]
fn warm_worker_exits_when_parent_dies_with_stdin_still_open() {
    let dir = std::env::temp_dir().join(format!("psh-warm-parent-exit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ready_path = dir.join("ready");
    let exe = std::env::current_exe().unwrap();

    let (pipe_r, _pipe_w) = std::io::pipe().unwrap();
    let mut parent = Command::new("/bin/sh")
        .args([
            "-c",
            r#"exec 3<&0; PSH_WARM_TEST_CHILD=1 "$1" --exact warm_worker_child_entry --nocapture <&3 >"$2" 2>/dev/null & pid=$!; printf '%s\n' "$pid"; sleep 60"#,
            "_",
            exe.to_str().unwrap(),
            ready_path.to_str().unwrap(),
        ])
        .stdin(Stdio::from(pipe_r))
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let mut parent_stdout = parent.stdout.take().unwrap();
    let mut pid_buf = Vec::new();
    let mut byte = [0_u8; 1];
    while parent_stdout.read(&mut byte).unwrap() == 1 {
        if byte[0] == b'\n' {
            break;
        }
        pid_buf.push(byte[0]);
    }
    let warm_pid: i32 = std::str::from_utf8(&pid_buf)
        .unwrap()
        .trim()
        .parse()
        .expect("warm worker pid");

    let ready_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < ready_deadline {
        if std::fs::read(&ready_path).is_ok_and(|bytes| bytes.contains(&0)) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        std::fs::read(&ready_path).unwrap_or_default().contains(&0),
        "warm worker did not signal readiness"
    );
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        is_alive(warm_pid),
        "warm worker {warm_pid} exited before parent died"
    );

    let _ = parent.kill();
    let _ = parent.wait();

    let exit_deadline = Instant::now() + Duration::from_secs(5);
    let mut exited = false;
    while Instant::now() < exit_deadline {
        if !is_alive(warm_pid) {
            exited = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    if !exited {
        let _ = nanocode_sys::unix::signal_process(warm_pid, nanocode_sys::libc::SIGKILL);
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        exited,
        "warm psh worker {warm_pid} survived parent exit while stdin remained open"
    );
}
