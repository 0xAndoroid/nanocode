use std::{
    ffi::OsString,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode_home::{SessionContext, SessionSettings};
pub use nanocode_process::{CommandPolicy, PolicyCommand};
use nanocode_tool_runtime::Tools;
use nanocode_tools::ToolCollection as _;

use crate::{Hand, HandError};

pub struct HandConfig {
    pub name: String,
    pub directory: PathBuf,
    pub nanocode_home: PathBuf,
    pub settings: SessionSettings,
    pub environment: Vec<(OsString, OsString)>,
    pub pass_env: Vec<(OsString, OsString)>,
    pub pyrepl: Result<nanocode_home::PythonWorker, String>,
    pub policy: CommandPolicy,
}

#[derive(Clone, Debug)]
pub struct HandWorkspace {
    pub name: String,
    pub cwd: PathBuf,
    pub home: PathBuf,
    pub nanocode_home: PathBuf,
    pub project_instructions: Option<String>,
    pub user_instructions: Option<String>,
    pub skills: Vec<(String, PathBuf)>,
}

fn invalid(error: impl std::fmt::Display) -> HandError {
    HandError::invalid(error)
}

pub fn configured_tools(
    directory: &Path,
    context: Arc<SessionContext>,
) -> Result<Tools, HandError> {
    let agy = nanocode_backend_antigravity_tools::host_tools(
        directory.to_owned(),
        context.nanocode_home.join("antigravity"),
        Arc::new(nanocode_backend_antigravity_tools::LocalFiles),
        Arc::new(nanocode_process::ShellSessions::with_environment(
            Arc::clone(&context),
            Default::default(),
        )),
        Arc::clone(&context),
    )
    .map_err(invalid)?;
    let mut tools = crate::tools(directory, Arc::clone(&context))?
        .add_shared_tools(agy.registered_tools().cloned())
        .map_err(invalid)?;
    for policy in agy.code_mode_policies() {
        tools = tools.with_code_mode_policy(policy);
    }
    let settings = &context.settings;
    if [&settings.web_search_command, &settings.web_fetch_command]
        .into_iter()
        .flatten()
        .any(|argv| !argv.is_empty())
    {
        tools = tools
            .into_builder()
            .tool(nanocode_backend_codex_tools::web_search::command_tool(
                directory.to_owned(),
                context,
            ))
            .build()
            .map_err(invalid)?;
    }
    Ok(tools)
}

pub async fn listen_configured(
    address: SocketAddr,
    token: String,
    config: HandConfig,
) -> Result<(Hand, HandWorkspace), HandError> {
    if !address.ip().is_loopback() || token.trim().is_empty() {
        return Err(invalid(
            "configured hand requires loopback and a nonempty token",
        ));
    }
    if !config.directory.is_absolute()
        || !config.nanocode_home.is_absolute()
        || config
            .pyrepl
            .as_ref()
            .is_ok_and(|worker| !worker.absolute_paths())
    {
        return Err(invalid("configured hand paths must be absolute"));
    }
    if config
        .environment
        .iter()
        .chain(&config.pass_env)
        .any(|(key, value)| {
            key.eq_ignore_ascii_case("NANOCODE_RUNNER_TOKEN")
                || value == token.as_str()
                || nanocode_home::SessionEnvironment::controls(key)
        })
    {
        return Err(invalid(
            "hand environment contains a reserved credential or session variable",
        ));
    }
    if config.pass_env.iter().any(|(name, _)| {
        ["HOME", "NANOCODE_HOME", "PATH", "SHELL"]
            .iter()
            .any(|reserved| name.eq_ignore_ascii_case(reserved))
    }) {
        return Err(invalid(
            "pass_env cannot override the Hand's home or shell environment",
        ));
    }

    let home = config
        .environment
        .iter()
        .rev()
        .find(|(key, _)| key == "HOME")
        .map(|(_, value)| PathBuf::from(value))
        .filter(|path| path.is_absolute())
        .ok_or_else(|| invalid("hand requires an absolute HOME"))?;
    let shell = config
        .environment
        .iter()
        .rev()
        .find(|(key, _)| key == "SHELL")
        .map(|(_, value)| PathBuf::from(value))
        .filter(|path| path.is_absolute())
        .ok_or_else(|| invalid("hand requires an absolute SHELL"))?;
    let mut context = SessionContext::new(
        config.nanocode_home,
        config.settings,
        config.environment,
        nanocode_home::SessionShell::System(shell),
        Some(config.policy),
    );
    context.pass_env = config.pass_env;
    context.pyrepl = config.pyrepl.map(|worker| nanocode_home::Python {
        worker,
        host: Arc::new(nanocode_process::NativePythonHost),
    });
    let context = Arc::new(context);
    nanocode_platform::spawn_blocking(move || {
        let cwd = config.directory.canonicalize().map_err(invalid)?;
        if !cwd.is_dir() || cwd.to_str().is_none() {
            return Err(invalid("hand workspace must be a UTF-8 directory"));
        }
        let agent = context.agent_home().map_err(invalid)?;
        let project = agent.project(&cwd);
        let project_instructions = (context.settings.load_project_instructions != Some(false))
            .then(|| project.read_instructions().combined())
            .flatten();
        let user_instructions = (context.settings.load_user_settings != Some(false))
            .then(|| agent.global_instructions().combined())
            .flatten();
        let mut roots = if context.settings.load_user_settings == Some(false) {
            Vec::new()
        } else {
            agent.skill_roots()
        };
        if context.settings.load_project_instructions != Some(false) {
            roots.extend(project.skill_roots());
        }
        let skills = nanocode_home::resolve_skills(&roots)
            .skills
            .into_iter()
            .map(|entry| (entry.name, entry.skill_md))
            .collect();
        let tools = configured_tools(&cwd, Arc::clone(&context))?;
        let hand = Hand::listen(address, token, tools, context)
            .name(&config.name)
            .directory(&cwd);
        Ok((
            hand,
            HandWorkspace {
                name: config.name,
                cwd,
                home,
                nanocode_home: agent.nanocode_home().to_owned(),
                project_instructions,
                user_instructions,
                skills,
            },
        ))
    })
    .await
    .map_err(invalid)?
}
