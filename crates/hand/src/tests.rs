use std::{
    ffi::OsString,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use nanocode_code_mode::{code_mode::pyrepl, embedded::CodeModeHost as _};
use nanocode_sync::oneshot;
use nanocode_tool_runtime::{
    ToolContext,
    attachment::AttachmentTarget,
    contract::ToolOutputBody,
    remote::{HandEvent, SocketPolicy, SocketTransport},
};

use crate::{
    HandConfig, PolicyCommand, PythonLease, PythonWorker, SessionSettings, listen_configured,
};

fn shell_path() -> PathBuf {
    for candidate in ["/bin/sh", "/usr/bin/sh", "/bin/bash"] {
        let path = PathBuf::from(candidate);
        if path.exists() {
            return path;
        }
    }
    PathBuf::from("/bin/sh")
}

#[test]
fn python_only_configured_hand_advertises_mcp_resolves_workspace_binds_pyrepl_and_enforces_policy()
{
    let tag = &nanocode_platform::uuid_v4().to_string()[..8];
    let root = PathBuf::from("/tmp").join(format!("nc-h-{tag}"));
    let workspace = root.join("w");
    let home = root.join("h");
    let nanocode_home = root.join("nh");
    let skill_dir = nanocode_home.join("skills").join("demo-skill");
    std::fs::create_dir_all(&workspace).expect("create workspace");
    std::fs::create_dir_all(&home).expect("create home");
    std::fs::create_dir_all(&skill_dir).expect("create skill dir");
    std::fs::write(workspace.join("CLAUDE.md"), "Project rule: alpha").expect("write project md");
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---
name: demo-skill
description: Demo hand skill
---
Use demo skill.
",
    )
    .expect("write skill");

    let env_vars: Vec<(OsString, OsString)> = vec![
        ("HOME".into(), home.as_os_str().to_owned()),
        ("SHELL".into(), shell_path().as_os_str().to_owned()),
        (
            "PATH".into(),
            std::env::var_os("PATH").unwrap_or_else(|| "/usr/bin:/bin".into()),
        ),
    ];
    let pyrepl_bin = pyrepl::discover_pyrepl_bin(&env_vars).expect("pyrepl binary on host");

    let denied_called = Arc::new(AtomicBool::new(false));
    let denied_flag = Arc::clone(&denied_called);
    let policy = Arc::new(
        move |command: PolicyCommand, _workspace: &std::path::Path| {
            let matched = match &command {
                PolicyCommand::Script(script) => script.contains("denied_sentinel_cmd"),
                PolicyCommand::Argv(argv) => {
                    argv.iter().any(|arg| arg.contains("denied_sentinel_cmd"))
                }
            };
            if matched {
                denied_flag.store(true, Ordering::SeqCst);
                return Err("blocked by hand command policy".to_owned());
            }
            Ok(())
        },
    );

    let config = HandConfig {
        name: "stage3a-python-hand".to_owned(),
        directory: workspace.clone(),
        nanocode_home,
        settings: SessionSettings::default(),
        environment: env_vars,
        pass_env: Vec::new(),
        pyrepl: Ok(PythonWorker {
            executable: pyrepl_bin,
            arguments: Vec::new(),
            lease: PythonLease::Session,
        }),
        policy,
    };

    let runtime = nanocode_executor::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("executor runtime");

    runtime.block_on(async {
        let token = "stage3a-hand-test-token".to_owned();
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let (hand, resolved) = listen_configured(addr, token.clone(), config)
            .await
            .expect("listen_configured");

        assert_eq!(resolved.name, "stage3a-python-hand");
        assert_eq!(
            resolved.cwd,
            workspace.canonicalize().expect("canonical workspace")
        );
        assert_eq!(resolved.home, home);
        assert!(
            resolved
                .project_instructions
                .as_deref()
                .is_some_and(|text| text.contains("Project rule: alpha")),
            "missing project instructions: {:?}",
            resolved.project_instructions
        );
        assert!(
            resolved
                .skills
                .iter()
                .any(|(name, path)| name == "demo-skill" && path.ends_with("SKILL.md")),
            "missing resolved demo-skill: {:?}",
            resolved.skills
        );

        let (endpoint_tx, endpoint_rx) = oneshot::channel();
        let mut endpoint_tx = Some(endpoint_tx);
        let server = nanocode_platform::spawn_task(hand.run(move |event| {
            if let HandEvent::Listening { endpoint } = event
                && let Some(tx) = endpoint_tx.take()
            {
                let _ = tx.send(endpoint);
            }
        }));

        let endpoint = endpoint_rx.await.expect("hand listening endpoint");
        let transport = SocketTransport::connect(
            AttachmentTarget::new(endpoint, token).expect("attachment target"),
            SocketPolicy::runner(),
        )
        .await
        .expect("connect to listening hand");
        let host = transport.into_host();
        let session_id = format!("hs-{tag}");

        assert!(
            host.forwards_mcp(&session_id),
            "listening hand should advertise MCP forwarding"
        );

        let ctx1 = ToolContext::new("test-model", &session_id, "call-py-1", &[], 10_000);
        let cell1 = host
            .execute(
                "persisted_value = 41 + 1
print(persisted_value)",
                ctx1,
            )
            .await
            .expect("first python cell");
        assert!(cell1.success, "cell1 failed: {:?}", cell1.output);
        let ToolOutputBody::Text(out1) = &cell1.output else {
            panic!("expected text output from cell1: {:?}", cell1.output);
        };
        assert!(out1.contains("42"), "unexpected cell1 output: {out1:?}");

        let ctx2 = ToolContext::new("test-model", &session_id, "call-py-2", &[], 10_000);
        let cell2 = host
            .execute("print(persisted_value)", ctx2)
            .await
            .expect("second python cell");
        assert!(cell2.success, "cell2 failed: {:?}", cell2.output);
        let ToolOutputBody::Text(out2) = &cell2.output else {
            panic!("expected text output from cell2: {:?}", cell2.output);
        };
        assert!(
            out2.contains("42"),
            "session PythonLease did not persist state across cells: {out2:?}"
        );

        let ctx3 = ToolContext::new("test-model", &session_id, "call-policy", &[], 10_000);
        let denied = host
            .execute(
                "try:
    out = tools.Bash(command='denied_sentinel_cmd')
    print('RETURNED:', out)
except Exception as err:
    print('DENIED:', err)
",
                ctx3,
            )
            .await
            .expect("policy guard cell");
        assert!(
            denied_called.load(Ordering::SeqCst),
            "CommandPolicy was not invoked"
        );
        let ToolOutputBody::Text(out3) = &denied.output else {
            panic!("expected text output from policy cell: {:?}", denied.output);
        };
        assert!(
            out3.contains("blocked by hand command policy"),
            "expected policy denial message in output, got: {out3:?}"
        );

        drop(host);
        server.abort();
    });

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn python_cells_and_tool_calls_run_after_the_session_directory_is_removed() {
    let tag = &nanocode_platform::uuid_v4().to_string()[..8];
    let root = PathBuf::from("/tmp").join(format!("nc-h-{tag}"));
    let home = root.join("h");
    std::fs::create_dir_all(root.join("w")).expect("create workspace");
    std::fs::create_dir_all(&home).expect("create home");
    let workspace = root.join("w").canonicalize().expect("canonical workspace");
    let env_vars: Vec<(OsString, OsString)> = vec![
        ("HOME".into(), home.as_os_str().to_owned()),
        ("SHELL".into(), shell_path().as_os_str().to_owned()),
        (
            "PATH".into(),
            std::env::var_os("PATH").unwrap_or_else(|| "/usr/bin:/bin".into()),
        ),
    ];
    let config = HandConfig {
        name: "missing-directory-hand".to_owned(),
        directory: workspace.clone(),
        nanocode_home: root.join("nh"),
        settings: SessionSettings::default(),
        pyrepl: Ok(PythonWorker {
            executable: pyrepl::discover_pyrepl_bin(&env_vars).expect("pyrepl binary on host"),
            arguments: Vec::new(),
            lease: PythonLease::Session,
        }),
        environment: env_vars,
        pass_env: Vec::new(),
        policy: Arc::new(
            |command: PolicyCommand, _: &std::path::Path| match command {
                PolicyCommand::Script(script) if script.contains("refused_sentinel") => {
                    Err("refused by the hand".to_owned())
                }
                _ => Ok(()),
            },
        ),
    };
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("executor runtime");

    runtime.block_on(async {
        let token = "missing-directory-token".to_owned();
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let (hand, _) = listen_configured(addr, token.clone(), config)
            .await
            .expect("listen_configured");
        let (endpoint_tx, endpoint_rx) = oneshot::channel();
        let mut endpoint_tx = Some(endpoint_tx);
        let server = nanocode_platform::spawn_task(hand.run(move |event| {
            if let HandEvent::Listening { endpoint } = event
                && let Some(tx) = endpoint_tx.take()
            {
                let _ = tx.send(endpoint);
            }
        }));
        let endpoint = endpoint_rx.await.expect("hand listening endpoint");
        let host = SocketTransport::connect(
            AttachmentTarget::new(endpoint, token).expect("attachment target"),
            SocketPolicy::runner(),
        )
        .await
        .expect("connect to listening hand")
        .into_host();
        let session_id = format!("hs-{tag}");
        let cell = async |call: &str, input: &str| {
            let context = ToolContext::new("test-model", &session_id, call, &[], 10_000);
            let cell = host.execute(input, context).await.expect("python cell");
            let ToolOutputBody::Text(text) = cell.output else {
                panic!("expected text output: {:?}", cell.output);
            };
            (cell.success, text)
        };

        let directory = workspace.to_str().expect("UTF-8 workspace");
        let (success, text) = cell(
            "before",
            "kept = 41\nprint(os.getcwd(), os.environ['PWD'], sep='\\n')",
        )
        .await;
        assert!(
            success && text.lines().filter(|line| *line == directory).count() == 2,
            "{text}"
        );
        std::fs::remove_dir_all(&workspace).expect("remove workspace");

        let probe = "print(kept + 1, os.environ['PWD'])
for relative in (os.getcwd, lambda: open('file')):
    try:
        relative()
    except FileNotFoundError:
        print('no working directory')
try:
    tools.Bash(command='refused_sentinel')
except Exception as error:
    print(error)
";
        let (success, text) = cell("after", probe).await;
        assert!(
            success
                && text.contains(&format!("42 {directory}"))
                && text.matches("no working directory").count() == 2
                && text.contains("refused by the hand")
                && text.contains(&format!("pyrepl: the working directory '{directory}'")),
            "{text}"
        );

        drop(host);
        server.abort();
    });

    let _ = std::fs::remove_dir_all(&root);
}
