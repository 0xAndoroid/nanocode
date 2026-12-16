use super::*;

pub(crate) fn inherit_root(mut rpc: RpcArgs, root: SessionArgs) -> Result<RpcArgs> {
    rpc.no_subagents |= root.no_subagents;
    rpc.auth_mode = root.auth_mode;
    rpc.account = root.account;
    rpc.home = rpc.home.or(root.home);
    rpc.pre_tool_hook = constrained("pre_tool_hook", root.pre_tool_hook, rpc.pre_tool_hook)?;
    rpc.pass_env.extend(root.pass_env);
    Ok(rpc)
}

fn constrained<T: PartialEq>(
    name: &str,
    process: Option<T>,
    requested: Option<T>,
) -> std::result::Result<Option<T>, String> {
    if let (Some(policy), Some(value)) = (&process, &requested)
        && policy != value
    {
        return Err(format!("{name} conflicts with process policy"));
    }
    Ok(process.or(requested))
}

#[derive(Deserialize)]
pub struct SessionOpenParams {
    pub harness: String,
    pub model: String,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tier: Option<String>,
    #[serde(default)]
    pub cyber_access_program: Option<String>,
    #[serde(default)]
    pub cache_ttl: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub auth_mode: Option<String>,
    #[serde(default, deserialize_with = "injected_auth")]
    pub injected_auth: Option<InjectedAuthState>,
    #[serde(default)]
    pub account: Option<String>,
    pub cwd: String,
    #[serde(default)]
    pub resume_session_id: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub instructions_file: Option<String>,
    #[serde(default)]
    pub context_window: Option<u64>,
    pub auto_compact_token_limit: Option<u64>,
    #[serde(flatten)]
    pub settings: nanocode_home::SessionSettings,
    #[serde(default)]
    pub finish_check: Option<bool>,
    #[serde(default)]
    pub pass_env: Vec<String>,
    #[serde(default)]
    pub pre_tool_hook: Option<String>,
}

fn injected_auth<'de, D: serde::Deserializer<'de>>(
    value: D,
) -> std::result::Result<Option<InjectedAuthState>, D::Error> {
    InjectedAuthState::deserialize(value)
        .map(Some)
        .map_err(|_| serde::de::Error::custom("invalid injected_auth"))
}

fn parse_auth_mode(value: &str) -> std::result::Result<AuthModeArg, String> {
    match value.trim() {
        "auto" => Ok(AuthModeArg::Auto),
        "plan" => Ok(AuthModeArg::Plan),
        "api-key" | "api_key" => Ok(AuthModeArg::ApiKey),
        other => Err(format!(
            "unknown auth_mode {other:?}; expected auto, plan, or api-key"
        )),
    }
}

pub fn build_session_args(
    rpc_args: &RpcArgs,
    params: &SessionOpenParams,
) -> std::result::Result<(SessionArgs, AuthModeArg), String> {
    let harness = HarnessArg::named(&params.harness).ok_or_else(|| {
        format!(
            "unknown harness {:?}; expected claude, codex, antigravity, or pi",
            params.harness
        )
    })?;
    if params.model.trim().is_empty() {
        return Err("session.open requires a non-empty model".to_owned());
    }
    if params.cwd.trim().is_empty() {
        return Err("session.open requires a non-empty cwd".to_owned());
    }
    if params.instructions.is_some() && params.instructions_file.is_some() {
        return Err(
            "session.open accepts either instructions or instructions_file, not both".to_owned(),
        );
    }
    let requested = params
        .auth_mode
        .as_deref()
        .map(parse_auth_mode)
        .transpose()?;
    let auth_mode = constrained("auth_mode", rpc_args.auth_mode, requested)?.unwrap_or_default();
    let account = constrained("account", rpc_args.account.clone(), params.account.clone())?;
    let pre_tool_hook = constrained(
        "pre_tool_hook",
        rpc_args.pre_tool_hook.clone(),
        params.pre_tool_hook.clone(),
    )?;
    let cyber_access_program = params
        .cyber_access_program
        .as_deref()
        .map(CyberAccessProgramArg::parse)
        .transpose()?;
    let cache_ttl = match params.cache_ttl.as_deref() {
        Some(value) => Some(CacheTtlArg::parse(value)?),
        None if harness == HarnessArg::Claude => Some(CacheTtlArg::OneHour),
        None => None,
    };

    let mut pass_env = rpc_args.pass_env.clone();
    for var in &params.pass_env {
        let trimmed = var.trim();
        if !trimmed.is_empty() && !pass_env.iter().any(|existing| existing == trimmed) {
            pass_env.push(trimmed.to_owned());
        }
    }
    let mut args = SessionArgs {
        harness: Some(harness),
        model: Some(params.model.clone()),
        thinking: params.thinking.clone(),
        tier: params.tier.clone(),
        cyber_access_program,
        cache_ttl,
        pi_provider: params.provider.clone(),
        pi_base_url: params.base_url.clone(),
        workspace: Some(PathBuf::from(&params.cwd)),
        home: rpc_args.home.clone(),
        resume: params.resume_session_id.clone(),
        system_prompt: params.instructions.clone(),
        system_prompt_file: params.instructions_file.as_ref().map(PathBuf::from),
        context_window: params.context_window,
        no_subagents: rpc_args.no_subagents || params.settings.no_subagents.unwrap_or(false),
        skip_finish_check: !params.finish_check.unwrap_or(false),
        pass_env,
        pre_tool_hook,
        auth_mode: Some(auth_mode),
        account: account.filter(|value| !value.trim().is_empty()),
        ..SessionArgs::default()
    };
    let _ = rpc_args.no_tempo_tools;
    args.gateway.no_tempo_tools = true;
    Ok((args, auth_mode))
}

pub(super) fn runner(root: &RemoteArgs, params: &Value) -> Result<RemoteArgs> {
    use crate::cli::RunnerModeArg;
    let mut args = root.clone();
    if args.runner_host.is_some() || args.runner_workspace.is_some() || args.tab {
        return Err("RPC supports only a connected replacement hand".into());
    }
    if args.runner_token.is_some() {
        return Err("RPC runner credentials require NANOCODE_RUNNER_TOKEN".into());
    }
    for (key, value) in params.as_object().into_iter().flatten() {
        match key.as_str() {
            "runner_connect" => {
                args.runner_connect = constrained(
                    key,
                    args.runner_connect,
                    Some(value.as_str().ok_or("invalid runner_connect")?.to_owned()),
                )?
            }
            "runner_name" => {
                args.runner_name = constrained(
                    key,
                    args.runner_name,
                    Some(value.as_str().ok_or("invalid runner_name")?.to_owned()),
                )?
            }
            "runner_mode" if value == "replace" => {
                args.runner_mode = constrained(key, args.runner_mode, Some(RunnerModeArg::Replace))?
            }
            "runner_call_timeout_ms" => {
                args.runner_call_timeout_ms = constrained(
                    key,
                    args.runner_call_timeout_ms,
                    Some(value.as_u64().ok_or("invalid runner_call_timeout_ms")?),
                )?
            }
            "runner_connect_timeout_ms" => {
                args.runner_connect_timeout_ms = constrained(
                    key,
                    args.runner_connect_timeout_ms,
                    Some(value.as_u64().ok_or("invalid runner_connect_timeout_ms")?),
                )?
            }
            "tab" => return Err("RPC does not support tab".into()),
            field if field.starts_with("runner") => {
                return Err("unsupported RPC runner setting".into());
            }
            _ => {}
        }
    }
    let Some(endpoint) = &args.runner_connect else {
        if args.runner_mode.is_some()
            || args.runner_name.is_some()
            || args.runner_call_timeout_ms.is_some()
            || args.runner_connect_timeout_ms.is_some()
            || crate::runner_token().is_some()
        {
            return Err("RPC runner settings require runner_connect".into());
        }
        return Ok(args);
    };
    if args.runner_mode != Some(RunnerModeArg::Replace) {
        return Err("RPC requires runner_mode replace".into());
    }
    if args.runner_connect_timeout_ms == Some(0) || args.runner_call_timeout_ms == Some(0) {
        return Err("runner timeouts must be positive".into());
    }
    let address = endpoint.strip_prefix("ws://").and_then(|host| {
        host.strip_suffix('/')
            .unwrap_or(host)
            .parse::<std::net::SocketAddr>()
            .ok()
    });
    if !address.is_some_and(|address| address.ip().is_loopback() && address.port() != 0) {
        return Err("RPC runner_connect requires a loopback ws:// address and port".into());
    }
    args.connect_once = true;
    Ok(args)
}

pub(super) fn connected_hand(host: &Host, expected: Option<&str>) -> Result<String> {
    let executors = host.runtime.runner_pool().code_mode_executors();
    let name = executors
        .default_executor()
        .ok_or("no replacement hand connected")?;
    if expected.is_some_and(|expected| expected != name.as_ref()) {
        return Err("connected hand does not match runner_name".into());
    }
    if !executors.connected(&name)?.runs_cells() {
        return Err("RPC replacement hand must run Code Mode".into());
    }
    Ok(name.to_string())
}
