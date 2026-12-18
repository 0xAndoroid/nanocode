use std::{
    env,
    ffi::OsString,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

const EDIT_POLL_MS: u64 = 50;
const PROBE_TICKS: u8 = 5;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const SPLIT_LUA: &str = concat!(
    "(function() ",
    "local args = vim.json.decode(_A); ",
    "vim.cmd('botright vnew'); ",
    "local ok, job = pcall(vim.fn.termopen, args); ",
    "if not ok or job <= 0 then ",
    "vim.cmd('close'); ",
    "error(ok and 'could not start nanocode' or job) ",
    "end; ",
    "vim.cmd('wincmd p'); ",
    "return job end)()",
);
const EDIT_LUA: &str = "vim.schedule(function() local args = vim.json.decode(_A); vim.cmd('botright split ' .. vim.fn.fnameescape(args[1])); local buf = vim.api.nvim_get_current_buf(); vim.bo[buf].bufhidden = 'wipe'; vim.bo[buf].filetype = 'markdown'; vim.api.nvim_create_autocmd('BufWipeout', { buffer = buf, once = true, callback = function() vim.fn.writefile({'done'}, args[2]) end }) end)";

pub(crate) enum HostEditOutcome {
    Closed(String),
    Disconnected(String),
    Failed(String),
}

pub(crate) fn server() -> Option<OsString> {
    env::var_os("NVIM").filter(|value| !value.is_empty())
}

pub(crate) fn split_arguments(
    address: &OsString,
    arguments: &[OsString],
) -> Result<Vec<OsString>, String> {
    let words = arguments
        .iter()
        .map(|argument| {
            argument
                .to_str()
                .ok_or_else(|| format!("{} is not valid UTF-8", argument.to_string_lossy()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let encoded = serde_json::to_string(&words)
        .map_err(|error| format!("could not encode split arguments: {error}"))?;
    Ok(remote_expr_arguments(
        address,
        &luaeval_expr(SPLIT_LUA, &encoded),
    ))
}

pub(crate) async fn edit_in_host(address: OsString, path: PathBuf) -> HostEditOutcome {
    let Some(path_str) = path.to_str() else {
        return HostEditOutcome::Failed(format!("{} is not valid UTF-8", path.display()));
    };
    let sentinel = sentinel_path(&path);
    let Some(sentinel_str) = sentinel.to_str() else {
        return HostEditOutcome::Failed(format!("{} is not valid UTF-8", sentinel.display()));
    };
    drop(nanocode_executor::fs::remove_file(&sentinel).await);
    let encoded = match serde_json::to_string(&[path_str, sentinel_str]) {
        Ok(encoded) => encoded,
        Err(error) => {
            return HostEditOutcome::Failed(format!("could not encode editor paths: {error}"));
        }
    };
    let expr = luaeval_expr(EDIT_LUA, &encoded);
    if let Err(error) = run_remote_expr(&address, &expr, REQUEST_TIMEOUT).await {
        return HostEditOutcome::Failed(error);
    }
    let poll_interval = Duration::from_millis(EDIT_POLL_MS);
    let mut ticks = 0u8;
    loop {
        if nanocode_executor::fs::try_exists(&sentinel)
            .await
            .unwrap_or(false)
        {
            return finish_edit(&path, &sentinel).await;
        }
        ticks = ticks.saturating_add(1);
        if ticks >= PROBE_TICKS {
            ticks = 0;
            if let Err(error) = run_remote_expr(&address, "1", PROBE_TIMEOUT).await {
                if nanocode_executor::fs::try_exists(&sentinel)
                    .await
                    .unwrap_or(false)
                {
                    return finish_edit(&path, &sentinel).await;
                }
                return HostEditOutcome::Disconnected(error);
            }
        }
        nanocode_platform::sleep(poll_interval).await;
    }
}

pub(crate) fn checktime() {
    let Some(address) = server() else {
        return;
    };
    nanocode_platform::spawn_task(async move {
        let mut command = nanocode_executor::process::Command::new("nvim");
        command
            .arg("--server")
            .arg(address)
            .arg("--remote-expr")
            .arg("execute('silent! checktime')")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        drop(command.status().await);
    });
}

async fn finish_edit(path: &Path, sentinel: &Path) -> HostEditOutcome {
    drop(nanocode_executor::fs::remove_file(sentinel).await);
    match nanocode_executor::fs::read_to_string(path).await {
        Ok(text) => HostEditOutcome::Closed(text),
        Err(error) => {
            HostEditOutcome::Disconnected(format!("could not read {}: {error}", path.display()))
        }
    }
}

async fn run_remote_expr(address: &OsString, expr: &str, limit: Duration) -> Result<(), String> {
    let args = remote_expr_arguments(address, expr);
    let mut command = nanocode_executor::process::Command::new("nvim");
    command
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let output = match nanocode_platform::timeout(limit, command.output()).await {
        Ok(result) => result.map_err(|error| format!("could not run nvim --server: {error}"))?,
        Err(_) => return Err("nvim --server timed out".to_owned()),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(if stderr.is_empty() {
            format!("nvim exited with {}", output.status)
        } else {
            format!("nvim failed: {stderr}")
        });
    }
    Ok(())
}

fn sentinel_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".done");
    PathBuf::from(name)
}

fn remote_expr_arguments(address: &OsString, expr: &str) -> Vec<OsString> {
    vec![
        OsString::from("--server"),
        address.clone(),
        OsString::from("--remote-expr"),
        OsString::from(expr),
    ]
}

fn luaeval_expr(code: &str, payload: &str) -> String {
    let code = escape_vim_single(code);
    let payload = escape_vim_single(payload);
    format!("luaeval('{code}', '{payload}')")
}

fn escape_vim_single(text: &str) -> String {
    text.replace('\'', "''")
}
