pub use crate::client::ImageDetail;
pub use nanocode_tools::{
    Tool, ToolContext, ToolInput, ToolOutput, ToolOutputBody, ToolOutputContent, ToolResult,
};

pub mod contract {
    pub use nanocode_tools::*;
}
pub use nanocode_image as image;

pub mod apply_patch;
mod code_mode_policy;
pub mod extensions;
pub mod standard;
pub use standard::StandardTool;
#[cfg(not(target_family = "wasm"))]
mod gateway_unsupported;
mod host;
pub mod jobs;
pub use host::{host_file_tools, host_tools};
mod plan;
mod shell;
mod up_next;
mod view_image;
#[cfg(not(target_family = "wasm"))]
pub mod workspace_runtime;
#[cfg(not(target_family = "wasm"))]
pub use workspace_runtime::WorkspaceTools;
#[cfg(unix)]
pub mod served;

mod runtime_config;

pub use runtime_config::{ImageGenerationConfig, WebSearchConfig};
pub mod image_generation;
pub use image_generation::{image_generation_tool, image_generation_tool_with_images};
#[cfg(not(target_family = "wasm"))]
pub mod web_search;
#[path = "web_search/host.rs"]
mod web_search_host;
pub use web_search_host::{chatgpt_web_search_tool, web_search_tool, web_search_tool_with_model};

pub use nanocode_tools::tool;

#[doc(hidden)]
pub use nanocode_tools::__private;

#[doc(hidden)]
pub use apply_patch::check_patch_parity_for_sim;

const CODE_MODE_OUTPUT_TOKENS: usize = 10_000;

pub fn tool_runtime(
    workspace: impl AsRef<std::path::Path>,
    config: &crate::client::tower::ResponsesServiceConfig,
    tools: &nanocode_tool_host::Tools,
) -> nanocode_tool_host::runtime::ToolRuntime {
    let workspace = workspace.as_ref();
    let settings = nanocode_home::session_settings();
    let tools = match tools.background_jobs_enabled()
        && settings.disable_background_tasks_tool != Some(true)
    {
        true => tools.clone(),
        false => tools
            .clone()
            .with_code_mode_policy(code_mode_policy::jobs_hidden_policy()),
    };
    let tools = tools
        .with_code_mode_policy(code_mode_policy::standard_tool_policy())
        .with_output_budget(CODE_MODE_OUTPUT_TOKENS);
    let tools = tools.with_full_exec_description();
    let up_next = up_next::offered(config.model);
    if tools.has_code_mode_host() {
        return nanocode_tool_host::runtime::ToolRuntime::new_with_tools(
            workspace,
            up_next::handlers(up_next),
            &tools,
        );
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let tools = if tools.workspace_enabled() && tools.workspace_source().is_none() {
            let source = match tools.background_jobs_enabled() {
                true => WorkspaceTools::with_jobs(workspace),
                false => WorkspaceTools::new(workspace),
            };
            tools.with_workspace_source(source.source)
        } else {
            tools
        };
        let standalone_search = tools.web_search_enabled()
            && (config.model.uses_responses_lite()
                || settings.web_search_command.is_some()
                || settings.web_fetch_command.is_some())
            && (settings.web_search_command.as_deref() != Some(&[])
                || settings
                    .web_fetch_command
                    .as_ref()
                    .is_some_and(|argv| !argv.is_empty()));
        let mut handlers = if standalone_search || tools.image_generation_enabled() {
            nanocode_tls::install_default_rustls_crypto_provider();
            handlers(
                standalone_search.then(|| WebSearchConfig {
                    endpoint: config.search_endpoint(),
                    auth: config.auth.clone(),
                    http_layer: config.http_layer.clone(),
                }),
                tools
                    .image_generation_enabled()
                    .then(|| ImageGenerationConfig {
                        api_base_url: config.api_base_url.clone(),
                        auth: config.auth.clone(),
                        save_root: workspace.to_path_buf(),
                        http_layer: config.http_layer.clone(),
                    }),
                tools
                    .remote_http_client()
                    .unwrap_or_else(nanocode_http::client),
            )
        } else {
            Vec::new()
        };
        if let Some(gateway) = config.responses_gateway.as_deref() {
            handlers = gateway_unsupported::wrap(
                handlers,
                &format!("the {} Responses gateway", gateway.name()),
            );
        } else if let Some(gateway) = config.chat_gateway.as_deref() {
            handlers = gateway_unsupported::wrap(
                handlers,
                &format!("the {} Chat Completions gateway", gateway.name()),
            );
        }
        if tools.workspace_enabled() && settings.disable_todo_tool != Some(true) {
            handlers.push(std::sync::Arc::new(plan::UpdatePlanTool::new()));
        }
        handlers.extend(up_next::handlers(up_next));
        nanocode_tool_host::runtime::ToolRuntime::new_with_tools(workspace, handlers, &tools)
    }
    #[cfg(target_family = "wasm")]
    {
        nanocode_tool_host::runtime::ToolRuntime::new_with_tools(
            workspace,
            up_next::handlers(up_next),
            &tools,
        )
    }
}

#[cfg(not(target_family = "wasm"))]
pub fn handlers(
    web: Option<WebSearchConfig>,
    image: Option<ImageGenerationConfig>,
    client: nanocode_http::Client,
) -> Vec<std::sync::Arc<dyn Tool>> {
    let mut tools: Vec<std::sync::Arc<dyn Tool>> = Vec::new();
    if let Some(config) = web {
        tools.push(std::sync::Arc::new(
            web_search::WebSearchHandler::with_client(config, client.clone()),
        ));
    }
    if let Some(config) = image {
        tools.push(std::sync::Arc::new(
            image_generation::ImageGenerationHandler::with_client(config, client),
        ));
    }
    tools
}

pub(crate) fn validate_tool_selection(
    tools: nanocode_tool_host::Tools,
) -> Result<nanocode_tool_host::Tools, nanocode_tool_host::ToolsBuildError> {
    if tools.has_code_mode_host() {
        return tools.with_builtin_names(std::iter::empty::<Box<str>>());
    }
    let names = [
        (tools.workspace_enabled(), StandardTool::ExecCommand.name()),
        (tools.workspace_enabled(), StandardTool::WriteStdin.name()),
        (
            tools.workspace_enabled()
                && nanocode_home::session_settings().disable_todo_tool != Some(true),
            StandardTool::UpdatePlan.name(),
        ),
        (tools.workspace_enabled(), StandardTool::ApplyPatch.name()),
        (tools.workspace_enabled(), StandardTool::ViewImage.name()),
        (tools.web_search_enabled(), "web__run"),
        (tools.image_generation_enabled(), "image_gen__imagegen"),
    ];
    tools.with_builtin_names(
        names
            .into_iter()
            .filter_map(|(enabled, name)| enabled.then_some(name)),
    )
}

#[doc(hidden)]
pub fn check_full_exec_description_for_sim(headless: bool) -> Result<(), String> {
    let mut config = crate::client::ModelConfig::for_sim(crate::client::Model::Sol62);
    config.headless = headless;
    config.codesign = true;
    let runtime = tool_runtime(
        std::path::Path::new("."),
        &config,
        &nanocode_tool_host::Tools::default(),
    );
    let (specs, _) = crate::__private::try_model_contract(&runtime, "sim")?;
    let python_desc = specs.iter().find_map(|spec| match spec {
        crate::client::ToolDefinition::Function {
            name, description, ..
        } if name.as_ref() == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME => {
            Some(description.as_ref())
        }
        _ => None,
    });
    match python_desc {
        Some(desc) if desc.contains("pyrepl") && desc.contains("tools.") => Ok(()),
        Some(desc) => Err(format!(
            "python description missing pyrepl/tools guidance (len={})",
            desc.len()
        )),
        None => Err("missing python tool in default Code Mode runtime".to_owned()),
    }
}

#[cfg(test)]
mod python_tool_tests {
    use super::*;

    #[test]
    fn codex_advertises_native_python_tool_with_no_js_exec() {
        let config = crate::client::ModelConfig::for_sim(crate::client::Model::Sol62);
        let runtime = tool_runtime(
            std::path::Path::new("."),
            &config,
            &nanocode_tool_host::Tools::default(),
        );
        let (specs, _) = crate::__private::try_model_contract(&runtime, "codex-py-test")
            .expect("codex model contract");
        let names: Vec<&str> = specs.iter().map(|spec| spec.name()).collect();
        assert!(names.contains(&"python"), "missing python tool: {names:?}");
        assert!(
            !names.contains(&"exec"),
            "unexpected JS exec tool: {names:?}"
        );
        assert!(
            !names.contains(&"wait"),
            "unexpected JS wait tool: {names:?}"
        );
        let py_spec = specs
            .iter()
            .find(|spec| spec.name() == "python")
            .expect("python spec");
        assert!(py_spec.description().contains("tools."));
        assert!(py_spec.description().contains("pyrepl"));
        assert!(
            !py_spec
                .parameters()
                .expect("python schema")
                .as_value()
                .to_string()
                .contains("exclusiveMinimum")
        );
        assert!(!runtime.supports_parallel_tool_calls("python"));
    }
}
