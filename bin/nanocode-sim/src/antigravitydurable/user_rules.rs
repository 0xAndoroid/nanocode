use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use nanocode_http::layer::{self, Response};

use super::*;

const EXTRA_INSTRUCTIONS: &str = "USER_RULES_EXTRA_INSTRUCTIONS_MARKER";
const GLOBAL_RULE: &str = "GLOBAL_AGENTS_MD_RULE_MARKER";
const PROJECT_RULE: &str = "PROJECT_AGENTS_MD_RULE_MARKER";
const UPDATED_RULE: &str = "UPDATED_PROJECT_AGENTS_MD_RULE_MARKER";
const LATER_RULE: &str = "LATER_PROJECT_AGENTS_MD_RULE_MARKER";
const SHARED_RULE: &str = "DEDUPED_SHARED_AGENTS_MD_RULE_MARKER";

struct TempRoot(PathBuf);

impl TempRoot {
    fn new(seed: u64) -> Result<Self, String> {
        static NEXT_ROOT: AtomicU64 = AtomicU64::new(0);
        let root_id = NEXT_ROOT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "nanocode-sim-antigravity-user-rules-{}-{seed}-{root_id}",
            std::process::id(),
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).map_err(|error| format!("create root: {error}"))?;
        assert!(root.is_dir());
        Ok(Self(root))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct CaptureSender {
    bodies: Atom<Vec<Value>>,
}

impl layer::Sender for CaptureSender {
    fn send(
        &self,
        request: layer::Request,
    ) -> layer::BoxFuture<'_, Result<Response, layer::Error>> {
        Box::pin(async move {
            let body: Value = serde_json::from_slice(&request.body.collect().await?)
                .map_err(|error| layer::Error::new(error.to_string()))?;
            self.bodies.update(|seen| seen.push(body.clone()));
            Ok(model_response(vec![json!({"text": DONE})], true))
        })
    }
}

fn prepare_case_dirs(
    root: &Path,
    case: &str,
    global_text: Option<&str>,
    project_text: Option<&str>,
) -> Result<(PathBuf, PathBuf), String> {
    assert!(!case.is_empty());
    let base = root.join(case);
    let home = base.join("home");
    let workspace = base.join("workspace");
    std::fs::create_dir_all(&home).map_err(|error| format!("create home: {error}"))?;
    std::fs::create_dir_all(&workspace).map_err(|error| format!("create workspace: {error}"))?;
    if let Some(text) = global_text {
        std::fs::write(home.join("AGENTS.md"), text)
            .map_err(|error| format!("write global AGENTS.md: {error}"))?;
    }
    if let Some(text) = project_text {
        std::fs::write(workspace.join("AGENTS.md"), text)
            .map_err(|error| format!("write workspace AGENTS.md: {error}"))?;
    }
    Ok((home, workspace))
}

fn build_harness(
    sender: Arc<CaptureSender>,
    app_data: PathBuf,
    nanocode_home: PathBuf,
) -> AntigravityHarness {
    assert!(!app_data.as_os_str().is_empty());
    assert!(!nanocode_home.as_os_str().is_empty());
    AntigravityHarness::new()
        .endpoint(Endpoint {
            base_url: "http://model.sim".to_owned(),
            auth: Auth::ApiKey("sim".to_owned()),
            user_agent: "sim".to_owned(),
            route: Route::GeminiApi,
            notice: None,
        })
        .sender(sender as Arc<dyn layer::Sender>)
        .app_data(app_data)
        .nanocode_home(nanocode_home)
}

async fn run_prompt(
    sender: Arc<CaptureSender>,
    media: &Media,
    storage: Store,
    home: PathBuf,
    workspace: PathBuf,
    session: &str,
    turn: u32,
) -> Result<String, String> {
    let app_data = home.join("app_data");
    let harness = build_harness(Arc::clone(&sender), app_data, home);
    let (store, facts) = media.open(storage).await?;
    let builder = Nanocode::builder()
        .instructions(EXTRA_INSTRUCTIONS)
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(workspace);
    let builder = match facts {
        Some(facts) => builder.gates(facts),
        None => builder.durability(store),
    };
    let runtime = builder
        .google(harness)
        .for_backend::<Gemini>()
        .model(MODEL)
        .build()
        .map_err(|error| format!("runtime build: {error}"))?;
    let (agent, events) = match turn {
        0 => runtime.spawn().session_id(session).build().await,
        _ => runtime.open_session(session).await,
    }
    .map_err(|error| format!("open: {error}"))?;
    drop(events);
    let req_id = format!("rules-{session}-{turn}");
    let done = agent
        .prompt(PromptRequest::new(PROMPT).request_id(req_id))
        .await
        .map_err(|error| format!("admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("result: {error}"))?;
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown: {error}"))?;
    if done.final_message != DONE {
        return Err(format!("expected {DONE:?}, got {:?}", done.final_message));
    }
    sender.bodies.read(|seen| {
        seen.last()
            .and_then(|body| body.pointer("/systemInstruction/parts/0/text"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| "missing systemInstruction text".to_owned())
    })
}

fn check_blank_and_single(
    blank: &str,
    global_only: &str,
    project_only: &str,
) -> Result<(), String> {
    assert!(!blank.is_empty());
    assert!(!global_only.is_empty());
    if blank.contains("<user_rules>") {
        return Err("blank AGENTS.md unexpectedly injected <user_rules>".to_owned());
    }
    if !global_only
        .contains("<RULE[user_global]>\nGLOBAL_AGENTS_MD_RULE_MARKER\n</RULE[user_global]>")
        || global_only.contains("<RULE[workspace]>")
    {
        return Err("antigravity_user_rules_dropped: global-only user_rules mismatch".to_owned());
    }
    if !project_only
        .contains("<RULE[workspace]>\nPROJECT_AGENTS_MD_RULE_MARKER\n</RULE[workspace]>")
        || project_only.contains("<RULE[user_global]>")
    {
        return Err("antigravity_user_rules_dropped: project-only user_rules mismatch".to_owned());
    }
    Ok(())
}

fn check_combined_and_dedupe(both: &str, resumed: &str, dedupe: &str) -> Result<(), String> {
    assert!(!both.is_empty());
    assert!(!dedupe.is_empty());
    let rules_at = both.find("<user_rules>").ok_or_else(|| {
        "antigravity_user_rules_dropped: combined missing <user_rules>".to_owned()
    })?;
    let global_at = both
        .find("<RULE[user_global]>")
        .ok_or_else(|| "combined missing <RULE[user_global]>".to_owned())?;
    let workspace_at = both
        .find("<RULE[workspace]>")
        .ok_or_else(|| "combined missing <RULE[workspace]>".to_owned())?;
    let extra_at = both
        .find(EXTRA_INSTRUCTIONS)
        .ok_or_else(|| "combined missing extra instructions".to_owned())?;
    let info_at = both
        .find("<session_information>")
        .ok_or_else(|| "combined missing <session_information>".to_owned())?;
    if !(rules_at < global_at
        && global_at < workspace_at
        && workspace_at < extra_at
        && extra_at < info_at)
    {
        return Err("user_rules ordering violated in combined systemInstruction".to_owned());
    }
    if both != resumed {
        return Err("resumed session diverged from pinned user_rules systemInstruction".to_owned());
    }
    if !dedupe.contains(&format!(
        "<RULE[user_global]>\n{SHARED_RULE}\n</RULE[user_global]>"
    )) {
        return Err("dedupe case missing <RULE[user_global]>".to_owned());
    }
    if dedupe.contains("<RULE[workspace]>") {
        return Err(
            "antigravity_user_rules_dedupe_dropped: identical global/project rules emitted twice"
                .to_owned(),
        );
    }
    Ok(())
}

async fn run_case(
    sender: &Arc<CaptureSender>,
    media: &Media,
    root: &Path,
    case: &str,
    session: &str,
    rules: (Option<&str>, Option<&str>),
) -> Result<String, String> {
    let (home, workspace) = prepare_case_dirs(root, case, rules.0, rules.1)?;
    run_prompt(
        Arc::clone(sender),
        media,
        Store::Kv,
        home,
        workspace,
        session,
        0,
    )
    .await
}

async fn check_reopened_rules(
    sender: &Arc<CaptureSender>,
    media: &Media,
    home: &Path,
    workspace: &Path,
    session: &str,
    pinned: &str,
) -> Result<(), String> {
    let reopens = [
        (PROJECT_RULE, [1, 0, 0]),
        (UPDATED_RULE, [1, 1, 0]),
        (UPDATED_RULE, [1, 1, 0]),
        (PROJECT_RULE, [2, 1, 0]),
        (PROJECT_RULE, [2, 1, 0]),
        (UPDATED_RULE, [2, 2, 0]),
        (LATER_RULE, [2, 2, 1]),
        (UPDATED_RULE, [2, 3, 1]),
        (UPDATED_RULE, [2, 3, 1]),
    ];
    for ((rule, expected), turn) in reopens.into_iter().zip(2..) {
        std::fs::write(workspace.join("AGENTS.md"), rule)
            .map_err(|error| format!("update workspace AGENTS.md: {error}"))?;
        nanocode_platform::sleep(nanocode_home::INSTRUCTION_CACHE_TTL).await;
        let system = run_prompt(
            Arc::clone(sender),
            media,
            Store::GateLog,
            home.to_path_buf(),
            workspace.to_path_buf(),
            session,
            turn,
        )
        .await?;
        if system != pinned {
            return Err(format!("reopen {turn}: changed the cached system prefix"));
        }
        let actual = sender.bodies.read(|seen| {
            let text = seen.last().map_or_else(String::new, Value::to_string);
            [PROJECT_RULE, UPDATED_RULE, LATER_RULE]
                .map(|rule| text.matches(&format!("\\n{rule}\\n")).count())
        });
        if actual != expected {
            return Err(format!(
                "reopen {turn} sent {actual:?} original, updated and later rules, \
                 expected {expected:?}"
            ));
        }
    }
    Ok(())
}

async fn run(seed: u64, media: &Media) -> Result<u64, String> {
    let root = TempRoot::new(seed)?;
    let sender = Arc::new(CaptureSender::default());
    let blank = run_case(
        &sender,
        media,
        root.path(),
        "blank",
        "0190f5a2-7c1e-7000-8000-00000000d101",
        (Some("  \n\t "), Some(" \n")),
    )
    .await?;
    let global_only = run_case(
        &sender,
        media,
        root.path(),
        "global",
        "0190f5a2-7c1e-7000-8000-00000000d102",
        (Some(GLOBAL_RULE), None),
    )
    .await?;
    let project_only = run_case(
        &sender,
        media,
        root.path(),
        "project",
        "0190f5a2-7c1e-7000-8000-00000000d103",
        (None, Some(PROJECT_RULE)),
    )
    .await?;
    let (h_both, w_both) =
        prepare_case_dirs(root.path(), "both", Some(GLOBAL_RULE), Some(PROJECT_RULE))?;
    let both_id = "0190f5a2-7c1e-7000-8000-00000000d104";
    let both = run_prompt(
        Arc::clone(&sender),
        media,
        Store::GateLog,
        h_both.clone(),
        w_both.clone(),
        both_id,
        0,
    )
    .await?;
    let resumed = run_prompt(
        Arc::clone(&sender),
        media,
        Store::GateLog,
        h_both.clone(),
        w_both.clone(),
        both_id,
        1,
    )
    .await?;
    check_reopened_rules(&sender, media, &h_both, &w_both, both_id, &both).await?;
    let shared_nl = format!("{SHARED_RULE}\n\n");
    let dedupe = run_case(
        &sender,
        media,
        root.path(),
        "dedupe",
        "0190f5a2-7c1e-7000-8000-00000000d105",
        (Some(&shared_nl), Some(SHARED_RULE)),
    )
    .await?;
    check_blank_and_single(&blank, &global_only, &project_only)?;
    check_combined_and_dedupe(&both, &resumed, &dedupe)?;
    Ok(u64::try_from(sender.bodies.read(Vec::len)).unwrap_or(0))
}

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let clock = Arc::new(Clock::new());
    crate::host::enter(seed, &clock);
    let media = media(seed, &clock);
    let mut wrong = Vec::new();
    let calls = match epoch(seed, &clock, "antigravity user_rules", run(seed, &media)) {
        (_, Some(Ok(calls))) => calls,
        (_, Some(Err(error))) => {
            wrong.push(error);
            0
        }
        (ended, None) => {
            wrong.push(format!(
                "antigravity user_rules ended {ended:?} without a result"
            ));
            0
        }
    };
    (calls, wrong)
}
