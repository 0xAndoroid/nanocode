#![cfg(unix)]

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode_cli::embedded::{Cua, OpenOptions, Session};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "embedded-cua-{name}-{}-{}",
            std::process::id(),
            nanocode_platform::uuid_v4()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn base_options(root: &Path) -> OpenOptions {
    let home = root.join("nanocode");
    let workspace = root.join("workspace");
    let tool_home = root.join("home");
    for dir in [&home, &workspace, &tool_home] {
        fs::create_dir_all(dir).unwrap();
    }
    OpenOptions {
        home,
        cwd: workspace.display().to_string(),
        harness: "claude".into(),
        model: "claude-sonnet-4-6".into(),
        auth_mode: Some("api-key".into()),
        env: HashMap::from([("ANTHROPIC_API_KEY".to_owned(), "local-fixture".to_owned())]),
        environment: vec![
            ("HOME".into(), tool_home.into_os_string()),
            ("PATH".into(), std::env::var_os("PATH").unwrap_or_default()),
        ],
        policy: Some(Arc::new(|_: &str, _: &Path| Ok(()))),
        ..OpenOptions::default()
    }
}

#[test]
fn embedded_session_without_cua_driver_fails_loudly_instead_of_running_current_exe() {
    let dir = TempDir::new("unconfigured");
    let options = base_options(&dir.0);
    assert_eq!(options.cua, Cua::Unconfigured);
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let error = runtime
        .block_on(Session::open(options))
        .err()
        .expect("unconfigured local embedded session must fail loudly");
    let message = error.to_string();
    assert!(
        message.contains("OpenOptions::cua"),
        "expected error naming OpenOptions::cua, got: {message}"
    );
}

#[test]
fn embedded_session_with_missing_cua_driver_marks_unavailable_instead_of_failing_open() {
    let dir = TempDir::new("missing");
    let missing = dir.0.join("no-such-cua-driver");
    let mut options = base_options(&dir.0);
    options.cua = Cua::Driver(missing.clone());
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let reason = runtime.block_on(async {
        let session = Session::open(options)
            .await
            .expect("missing cua-driver must not fail Session::open");
        let reason = session.computer_use_unavailable();
        session.close(false).await.unwrap();
        reason
    });
    let reason = reason.expect("missing cua-driver must mark computer use unavailable");
    assert!(
        reason.contains(&missing.display().to_string()),
        "expected unavailable reason naming missing driver path, got: {reason}"
    );
}
