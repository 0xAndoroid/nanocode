use nanocode_agent_core::{AgentHandle, NanocodeError, Origin, Result};
use nanocode_tool_host::{Tool, Tools};
use nanocode_tools::ToolCollection as _;
use std::{path::PathBuf, sync::Arc};

pub fn install_default_tools(
    workspace: PathBuf,
    handle: &AgentHandle,
    selected: Option<Tools>,
    additive: Vec<Arc<dyn Tool>>,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<crate::ClaudeTools> {
    install_default_tools_with_process_routes(workspace, handle, selected, additive, None, context)
}

pub fn install_default_tools_with_process_routes(
    workspace: PathBuf,
    handle: &AgentHandle,
    selected: Option<Tools>,
    additive: Vec<Arc<dyn Tool>>,
    process_routes: Option<Arc<dyn nanocode_tool_host::attachment::ProcessRouteStore>>,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<crate::ClaudeTools> {
    install_default_tools_with_runner_pool(
        workspace,
        handle,
        selected,
        additive,
        process_routes,
        None,
        context,
    )
}

pub fn runner_tools(
    workspace: PathBuf,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools> {
    let executor = Arc::new(nanocode_process::NativeForeground(Arc::clone(&context)));
    runner_tools_with_executor(workspace, executor, context)
}

pub fn runner_tools_with_executor(
    workspace: PathBuf,
    executor: Arc<dyn nanocode_process_contracts::ForegroundExecutor>,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools> {
    let files = crate::tools::ClaudeWorkspaceFiles::new(&workspace, Arc::clone(&context)).map_err(
        |error| {
            NanocodeError::InvalidRequest(format!(
                "Claude file tools require the runner workspace {}: {error}",
                workspace.display()
            ))
        },
    )?;
    crate::claude_files::selection(
        &Arc::new(files),
        workspace.clone(),
        Arc::new(nanocode_sync::Atom::new(workspace)),
        None,
        Arc::new(crate::claude_bash::Jobs::default()),
        executor,
        context,
    )
    .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandFiles {
    #[default]
    Machine,
    Confined,
}

pub fn hand_tools(
    directory: PathBuf,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools> {
    hand_tools_with(directory, HandFiles::Machine, context)
}

pub fn hand_tools_with(
    directory: PathBuf,
    files: HandFiles,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools> {
    let files = match files {
        HandFiles::Machine => {
            crate::tools::ClaudeWorkspaceFiles::machine(&directory, Arc::clone(&context))
        }
        HandFiles::Confined => {
            crate::tools::ClaudeWorkspaceFiles::confined(&directory, Arc::clone(&context))
        }
    }
    .map_err(|error| {
        NanocodeError::InvalidRequest(format!(
            "Claude file tools require the hand directory {}: {error}",
            directory.display()
        ))
    })?;
    let tools = crate::claude_files::selection(
        &Arc::new(files),
        directory.clone(),
        Arc::new(nanocode_sync::Atom::new(directory.clone())),
        None,
        Arc::new(crate::claude_bash::Jobs::default()),
        Arc::new(nanocode_process::NativeForeground(Arc::clone(&context))),
        Arc::clone(&context),
    )
    .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
    let mut builder = tools.into_builder();
    let settings = &context.settings;
    for (name, command) in [
        ("WebFetch", &settings.web_fetch_command),
        ("WebSearch", &settings.web_search_command),
    ] {
        if let Some(argv) = command.as_ref().filter(|argv| !argv.is_empty()) {
            let upstream = nanocode_backend_claude_tools::upstream::tool(name);
            builder = builder.tool(nanocode_tool_host::FunctionTool::new(
                name,
                upstream.description.to_string(),
                upstream.input_schema(),
                Arc::new(CommandWeb {
                    directory: directory.clone(),
                    argv: argv.clone(),
                    context: Arc::clone(&context),
                }),
            ));
        }
    }
    builder
        .build()
        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))
}

struct CommandWeb {
    directory: PathBuf,
    argv: Vec<String>,
    context: Arc<nanocode_home::SessionContext>,
}

impl nanocode_tool_host::FunctionHandler for CommandWeb {
    fn call<'a>(
        &'a self,
        name: &'a str,
        input: serde_json::Value,
        _: nanocode_tool_host::ToolContext<'a>,
    ) -> nanocode_tool_host::embedded::HostFuture<'a, std::result::Result<serde_json::Value, String>>
    {
        Box::pin(async move {
            let supported: &[&str] = match name {
                "WebSearch" => &["query"],
                "WebFetch" => &["url", "prompt"],
                _ => return Err(format!("unsupported Hand web tool {name}")),
            };
            if let Some(key) = input
                .as_object()
                .and_then(|args| args.keys().find(|key| !supported.contains(&key.as_str())))
            {
                return Err(format!("unsupported {name} option: {key}"));
            }
            crate::agent::command_web(&self.directory, &self.argv, name, &input, &self.context)
                .await
                .map(serde_json::Value::String)
        })
    }
}

pub fn install_default_tools_with_runner_pool(
    workspace: PathBuf,
    handle: &AgentHandle,
    selected: Option<Tools>,
    additive: Vec<Arc<dyn Tool>>,
    process_routes: Option<Arc<dyn nanocode_tool_host::attachment::ProcessRouteStore>>,
    runner_pool: Option<nanocode_tool_host::attachment::RunnerRouting>,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<crate::ClaudeTools> {
    install_default_tools_with_providers(
        workspace,
        handle,
        selected,
        Ok,
        additive,
        process_routes,
        runner_pool,
        Arc::new(nanocode_process::NativeForeground(Arc::clone(&context))),
        &[],
        crate::claude_tools::InstallMode::default(),
        false,
        context,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn install_default_tools_with_providers(
    workspace: PathBuf,
    handle: &AgentHandle,
    selected: Option<Tools>,
    prepare: impl FnOnce(Tools) -> Result<Tools>,
    additive: Vec<Arc<dyn Tool>>,
    process_routes: Option<Arc<dyn nanocode_tool_host::attachment::ProcessRouteStore>>,
    runner_pool: Option<nanocode_tool_host::attachment::RunnerRouting>,
    executor: Arc<dyn nanocode_process_contracts::ForegroundExecutor>,
    providers: &[Arc<dyn nanocode_tool_host::runtime::DynamicToolProvider>],
    mode: crate::claude_tools::InstallMode,
    direct: bool,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<crate::ClaudeTools> {
    let headless = mode.headless;
    let jobs = Arc::new(crate::claude_bash::Jobs::with_subagents(&additive));
    let mut cwd = None;
    let selected = prepare(match selected {
        Some(tools) => tools,
        None => {
            let files = crate::tools::ClaudeWorkspaceFiles::new(&workspace, Arc::clone(&context))
                .map_err(|error| {
                NanocodeError::InvalidRequest(format!(
                    "Claude file tools require the runtime workspace {}: {error}",
                    workspace.display()
                ))
            })?;
            let current = Arc::new(nanocode_sync::Atom::new(workspace.clone()));
            cwd = Some(Arc::clone(&current));
            crate::claude_files::selection(
                &Arc::new(files),
                workspace.clone(),
                current,
                Some(handle.session_environment()),
                jobs.clone(),
                executor,
                Arc::clone(&context),
            )
            .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?
        }
    })?;
    let selected = if selected.has_code_mode_host() {
        selected
    } else {
        let selected = match process_routes {
            Some(store) => selected.with_default_process_route_store(store),
            None => selected,
        };
        match runner_pool {
            Some(pool) => selected.with_runner_pool(pool),
            None => selected,
        }
    };
    let builder = match direct {
        true => selected
            .into_builder()
            .exposure(nanocode_tool_host::ToolExposure::DirectOnly),
        false => selected.into_builder(),
    };
    let mut selected = providers
        .iter()
        .fold(builder, |builder, provider| {
            builder.shared_provider(provider.clone())
        })
        .build()
        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
    selected = selected.add_shared_tools(additive)?;
    let remote_host = selected.has_code_mode_host();
    let delivery = match (handle.origin() == Origin::Subagent, headless, direct) {
        (true, _, _) => crate::claude_bash::Delivery::EndsWithTurn,
        (false, true, true) => crate::claude_bash::Delivery::Merged,
        (false, true, false) => crate::claude_bash::Delivery::Held,
        (false, false, _) => crate::claude_bash::Delivery::Prompted,
    };
    let bound = jobs.clone();
    let reaped = jobs.clone();
    let held = jobs.clone();
    let tools = crate::claude_tools::install(
        &selected,
        workspace,
        handle,
        crate::claude_tools::InstallMode {
            headless: mode.headless && remote_host,
            host_reinvokes_root: mode.host_reinvokes_root,
        },
        context,
    )?
    .adapter_shutdown(move || {
        let jobs = jobs.clone();
        async move {
            jobs.shutdown().await;
        }
    })
    .agent_bound(move |agent, steer| bound.bind(agent, steer, delivery));
    let tools = match cwd {
        Some(cwd) => tools.working_directory(cwd),
        None => tools,
    };
    let tools = if remote_host {
        tools
    } else {
        match delivery {
            crate::claude_bash::Delivery::Held => tools.turn_hold(move |_| held.hold()),
            crate::claude_bash::Delivery::Merged => {
                let merged = held.clone();
                tools
                    .turn_hold(move |_| held.hold())
                    .round_notices(move || {
                        merged
                            .round_notices()
                            .iter()
                            .map(|notice| crate::notification::round_notice(notice))
                            .collect()
                    })
            }
            _ => tools,
        }
    };
    Ok(
        if !matches!(delivery, crate::claude_bash::Delivery::Prompted) {
            tools.adapter_cleanup(move || {
                let jobs = reaped.clone();
                async move {
                    jobs.reap();
                }
            })
        } else {
            tools
        },
    )
}
