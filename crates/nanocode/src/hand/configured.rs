use super::Hand;
use crate::{NanocodeError, Tools};
use nanocode_home::{AgentHome, SessionSettings};
use nanocode_process::SessionScope;
use nanocode_tools::ToolCollection as _;
use std::{
    ffi::OsString,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
};

pub use nanocode_process::CommandPolicy;

pub struct HandConfig {
    pub name: String,
    pub directory: PathBuf,
    pub nanocode_home: PathBuf,
    pub settings: SessionSettings,
    pub environment: Vec<(OsString, OsString)>,
    pub pass_env: Vec<(OsString, OsString)>,
    pub pyrepl_bin: PathBuf,
    pub pre_tool_hook: Option<CommandPolicy>,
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

fn invalid(error: impl std::fmt::Display) -> NanocodeError {
    NanocodeError::InvalidRequest(error.to_string())
}

pub fn configured_tools(directory: &Path) -> Result<Tools, NanocodeError> {
    let home = AgentHome::from_env().map_err(invalid)?;
    let agy = crate::antigravity::host_tools(
        directory.to_owned(),
        home.nanocode_home().join("antigravity"),
        Arc::new(crate::antigravity::LocalFiles),
        Arc::new(nanocode_process::ShellSessions::with_environment(
            Default::default(),
        )),
    )
    .map_err(invalid)?;
    let mut tools = super::tools(directory)?
        .add_shared_tools(agy.registered_tools().cloned())
        .map_err(invalid)?;
    for policy in agy.code_mode_policies() {
        tools = tools.with_code_mode_policy(policy);
    }
    let settings = nanocode_home::session_settings();
    if [&settings.web_search_command, &settings.web_fetch_command]
        .into_iter()
        .flatten()
        .any(|argv| !argv.is_empty())
    {
        tools = tools
            .into_builder()
            .tool(crate::codex_tools::web_search::command_tool(
                directory.to_owned(),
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
) -> Result<(Hand, HandWorkspace), NanocodeError> {
    if !address.ip().is_loopback() || token.trim().is_empty() {
        return Err(invalid(
            "configured hand requires loopback and a nonempty token",
        ));
    }
    if !config.directory.is_absolute()
        || !config.nanocode_home.is_absolute()
        || !config.pyrepl_bin.is_absolute()
        || config
            .settings
            .python_lease
            .as_deref()
            .is_some_and(|path| !Path::new(path).is_absolute())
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
    if config.pre_tool_hook.is_none() {
        return Err(invalid("configured hand requires a command policy"));
    }
    let scope = Arc::new(SessionScope {
        settings: Arc::new(config.settings),
        nanocode_home: config.nanocode_home,
        environment: config.environment,
        pass_env: config.pass_env,
        pyrepl_bin: Some(config.pyrepl_bin),
        pre_tool_hook: config.pre_tool_hook,
    });
    let home = scope
        .var_os("HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .ok_or_else(|| invalid("hand requires an absolute HOME"))?;
    if !scope
        .var_os("SHELL")
        .is_some_and(|path| Path::new(&path).is_absolute())
    {
        return Err(invalid("hand requires an absolute SHELL"));
    }
    let local = Arc::clone(&scope);
    scope
        .run(async move {
            nanocode_platform::spawn_blocking(move || {
                let cwd = config.directory.canonicalize().map_err(invalid)?;
                if !cwd.is_dir() || cwd.to_str().is_none() {
                    return Err(invalid("hand workspace must be a UTF-8 directory"));
                }
                let agent = AgentHome::from_env().map_err(invalid)?;
                let project = agent.project(&cwd);
                let project_instructions = (local.settings.load_project_instructions
                    != Some(false))
                .then(|| project.read_instructions().combined())
                .flatten();
                let user_instructions = agent.global_instructions().combined();
                let mut roots = if local.settings.load_user_settings == Some(false) {
                    Vec::new()
                } else {
                    agent.skill_roots()
                };
                if local.settings.load_project_instructions != Some(false) {
                    roots.extend(project.skill_roots());
                }
                let skills = nanocode_home::resolve_skills(&roots)
                    .skills
                    .into_iter()
                    .map(|entry| (entry.name, entry.skill_md))
                    .collect();
                let hand = Hand::listen(address, token, configured_tools(&cwd)?)
                    .name(&config.name)
                    .directory(&cwd)
                    .session_scope(local);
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
        })
        .await
}
