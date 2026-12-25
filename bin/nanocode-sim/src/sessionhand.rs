mod stage;

use std::process::ExitCode;

use nanocode_code_mode::sim::Mutation as CodeMode;
use nanocode_tool_host::sim::Mutation as ToolHost;
use stage::{Checked, HAND, Harness, Machine, Move, Stage, prompt, require, same_prompt};

#[derive(Clone, Copy)]
enum Broken {
    CodeMode(CodeMode),
    ToolHost(ToolHost),
}

const MUTATIONS: &[(&str, &[Broken])] = &[
    (
        "hand_facts_from_host",
        &[
            Broken::CodeMode(CodeMode::HandFactsFromHost),
            Broken::ToolHost(ToolHost::InstallWithoutHandFacts),
        ],
    ),
    (
        "install_without_hand_facts",
        &[Broken::ToolHost(ToolHost::InstallWithoutHandFacts)],
    ),
];

pub fn names() -> String {
    MUTATIONS
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>()
        .join("|")
}

fn apply(broken: &[Broken]) {
    nanocode_code_mode::sim::mutate(CodeMode::None);
    nanocode_tool_host::sim::mutate(ToolHost::None);
    for broken in broken {
        match broken {
            Broken::CodeMode(mutation) => nanocode_code_mode::sim::mutate(*mutation),
            Broken::ToolHost(mutation) => nanocode_tool_host::sim::mutate(*mutation),
        }
    }
}

async fn installed_after_a_lost_hand(harness: Harness) -> Checked {
    let stage = Stage::new(harness)?;
    let machine = Machine::new("machine")?;
    let hand = machine.serve(HAND).await?;
    let mut session = stage.open(&hand, None).await?;
    stage.turn(&mut session, "first").await?;
    stage.turn(&mut session, "second").await?;
    let live = prompt(harness, &stage.last())?;
    let summary = stage.hold_next(Move::Summary);
    let ticket = session
        .begin_compaction(None)
        .await
        .map_err(|error| format!("begin a compaction: {error}"))?
        .ok_or("a session with a turn had nothing to compact")?;
    summary.asked().await;
    if harness != Harness::Pi {
        require(prompt(harness, &stage.last())? == live, || {
            "the summary request has another prompt than the live one".to_owned()
        })?;
    }
    hand.lose(&session).await?;
    summary.release();
    let receipt = ticket.receipt().await;
    require(receipt.installed().is_some(), || {
        format!("the summary settled {}", receipt.status())
    })?;
    let id = session.id().to_owned();
    stage.close(session).await?;
    let hand = machine.serve(HAND).await?;
    let mut session = stage.open(&hand, Some(id)).await?;
    stage.turn(&mut session, "third").await?;
    let stored = prompt(harness, &stage.last())?;
    stage.close(session).await?;
    same_prompt("an install without a connected hand", &stored, &live)
}

async fn install_without_facts() -> Checked {
    let executors = nanocode_code_mode::remote::CodeModeExecutors::new();
    executors.select_prompt_hand("session", Some("absent"));
    let tools = nanocode::Tools::builder()
        .without_defaults()
        .code_mode_executors(executors)
        .build()
        .map_err(|error| error.to_string())?;
    let directory = std::env::temp_dir();
    let context = std::sync::Arc::new(nanocode_home::SessionContext::new(
        directory.clone(),
        nanocode_home::SessionSettings::default(),
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ));
    let runtime = nanocode_tool_host::runtime::ToolRuntime::new_with_tools(
        directory,
        Vec::new(),
        &tools,
        context,
    );
    match runtime.compaction_model_specs("session", false).await {
        Err(_) => Ok(()),
        Ok(_) => Err("an install rendered a hand it knows nothing about".to_owned()),
    }
}

async fn check() -> Vec<String> {
    let mut wrong = Vec::new();
    if let Err(error) = install_without_facts().await {
        wrong.push(format!("install without facts: {error}"));
    }
    for harness in Harness::ALL {
        if let Err(error) = installed_after_a_lost_hand(harness).await {
            wrong.push(format!("{harness:?} installed after a lost hand: {error}"));
        }
    }
    wrong
}

pub fn run(args: &[String]) -> ExitCode {
    let named = args
        .windows(2)
        .find(|pair| pair[0] == "--mutation")
        .map(|pair| pair[1].as_str());
    let broken = match named {
        None => &[],
        Some(name) => match MUTATIONS.iter().find(|(known, _)| *known == name) {
            Some((_, broken)) => *broken,
            None => {
                println!("unknown session_hand mutation {name}");
                return ExitCode::FAILURE;
            }
        },
    };
    apply(broken);
    let wrong = match nanocode_executor::Runtime::new() {
        Ok(runtime) => runtime.block_on(check()),
        Err(error) => vec![format!("runtime: {error}")],
    };
    apply(&[]);
    for error in &wrong {
        println!("FAIL session_hand: {error}");
    }
    match (named, wrong.is_empty()) {
        (None, passed) => {
            println!(
                "RESULT scenario=session_hand passed={} failed={}",
                u8::from(passed),
                wrong.len()
            );
            ExitCode::from(u8::from(!passed))
        }
        (Some(name), false) => {
            println!("MUTATION {name} caught by 1 seeds");
            ExitCode::SUCCESS
        }
        (Some(name), true) => {
            println!("MUTATION {name} NOT caught");
            ExitCode::FAILURE
        }
    }
}
