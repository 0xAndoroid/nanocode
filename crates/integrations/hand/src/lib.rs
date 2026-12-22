#[cfg(not(target_family = "wasm"))]
pub use nanocode_home::{PythonLease, PythonWorker};
pub use nanocode_home::{SessionContext, SessionSettings, ShellCommands};

#[cfg(not(target_family = "wasm"))]
mod configured;
#[cfg(not(target_family = "wasm"))]
pub use configured::{
    CommandPolicy, HandConfig, HandWorkspace, PolicyCommand, configured_tools, listen_configured,
};
#[cfg(not(target_family = "wasm"))]
pub use nanocode_backend_claude_tools::HandFiles;
#[cfg(not(target_family = "wasm"))]
pub use nanocode_tool_runtime::remote::{
    Hand, HandCapabilities, HandEndpoint, HandEvent, HandPricing, PricedOperation, SocketPolicy,
    local_host_info,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HandError(String);

impl HandError {
    pub fn invalid(error: impl std::fmt::Display) -> Self {
        Self(error.to_string())
    }
}

impl std::fmt::Display for HandError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for HandError {}

#[cfg(not(target_family = "wasm"))]
pub fn tools(
    directory: impl Into<std::path::PathBuf>,
    context: std::sync::Arc<SessionContext>,
) -> Result<nanocode_tool_runtime::Tools, HandError> {
    tools_with(directory, HandFiles::Machine, context)
}

#[cfg(not(target_family = "wasm"))]
pub fn tools_with(
    directory: impl Into<std::path::PathBuf>,
    files: HandFiles,
    context: std::sync::Arc<SessionContext>,
) -> Result<nanocode_tool_runtime::Tools, HandError> {
    let directory = directory.into();
    let pi_tools = nanocode_backend_pi_tools::local_tools(
        directory.clone(),
        std::sync::Arc::new(nanocode_process::ShellSessions::with_environment(
            std::sync::Arc::clone(&context),
            std::sync::Arc::new(Vec::new()),
        )),
        std::sync::Arc::clone(&context),
    )
    .map_err(HandError::invalid)?;
    let base = nanocode_backend_claude_tools::hand_tools_with(
        directory.clone(),
        files,
        std::sync::Arc::clone(&context),
    )
    .map_err(HandError::invalid)?
    .into_builder()
    .add(nanocode_backend_codex_tools::WorkspaceTools::with_jobs(
        directory, context,
    ))
    .build()
    .map_err(HandError::invalid)?;
    use nanocode_tools::ToolCollection as _;
    let mut combined = base;
    for tool in pi_tools.registered_tools() {
        combined = combined
            .add_shared_tool(std::sync::Arc::clone(tool))
            .map_err(HandError::invalid)?;
    }
    Ok(combined)
}

#[cfg(not(target_family = "wasm"))]
pub fn connect(
    url: impl Into<String>,
    token: impl Into<String>,
    directory: impl Into<std::path::PathBuf>,
    context: std::sync::Arc<SessionContext>,
) -> Result<Hand, HandError> {
    connect_with(url, token, directory, HandFiles::Machine, context)
}

#[cfg(not(target_family = "wasm"))]
pub fn connect_with(
    url: impl Into<String>,
    token: impl Into<String>,
    directory: impl Into<std::path::PathBuf>,
    files: HandFiles,
    context: std::sync::Arc<SessionContext>,
) -> Result<Hand, HandError> {
    let directory = directory.into();
    let tools = tools_with(directory.clone(), files, std::sync::Arc::clone(&context))?;
    Ok(Hand::connect(url, token, tools, context)
        .raise_open_file_limit()
        .directory(directory))
}

#[cfg(not(target_family = "wasm"))]
pub fn listen(
    address: std::net::SocketAddr,
    token: impl Into<String>,
    directory: impl Into<std::path::PathBuf>,
    context: std::sync::Arc<SessionContext>,
) -> Result<Hand, HandError> {
    listen_with(address, token, directory, HandFiles::Machine, context)
}

#[cfg(not(target_family = "wasm"))]
pub fn listen_with(
    address: std::net::SocketAddr,
    token: impl Into<String>,
    directory: impl Into<std::path::PathBuf>,
    files: HandFiles,
    context: std::sync::Arc<SessionContext>,
) -> Result<Hand, HandError> {
    let directory = directory.into();
    let tools = tools_with(directory.clone(), files, std::sync::Arc::clone(&context))?;
    Ok(Hand::listen(address, token, tools, context)
        .raise_open_file_limit()
        .directory(directory))
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests;
