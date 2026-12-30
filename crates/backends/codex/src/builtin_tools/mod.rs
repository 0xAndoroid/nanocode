pub use crate::client::ImageDetail;
pub use nanocode_tools::{
    Tool, ToolContext, ToolInput, ToolOutput, ToolOutputBody, ToolOutputContent, ToolResult,
};

pub mod contract {
    pub use nanocode_tools::*;
}
pub use nanocode_image as image;

pub use nanocode_backend_codex_tools::{
    CODE_MODE_ONLY_TOOLS, StandardTool, apply_patch, code_mode_policy, host_file_tools, host_tools,
    jobs, standard,
};
#[cfg(not(target_family = "wasm"))]
pub use nanocode_backend_codex_tools::{WorkspaceTools, workspace_runtime};
pub mod extensions;
#[cfg(not(target_family = "wasm"))]
mod gateway_unsupported;
#[cfg(unix)]
pub mod served;
mod up_next;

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

#[derive(Clone, Copy, Eq, PartialEq, serde::Serialize)]
pub(crate) enum CodexWebMode {
    Disabled,
    NativeResponsesSearch,
    StandaloneCommand,
    StandaloneNative,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeWebRoute {
    Standalone,
    Responses,
}

pub const fn native_web_route(
    model: crate::Model,
    gateway: bool,
) -> Result<NativeWebRoute, &'static str> {
    if gateway {
        Err("Codex custom Responses or Chat Completions gateways do not support native web tools")
    } else if model.uses_responses_lite() {
        Ok(NativeWebRoute::Standalone)
    } else {
        Ok(NativeWebRoute::Responses)
    }
}

pub(crate) fn codex_web_mode(
    enabled: bool,
    config: &crate::client::ModelConfig,
    model: crate::Model,
    settings: &nanocode_home::SessionSettings,
) -> CodexWebMode {
    let python_only = settings.python_only == Some(true);
    let search = settings.web_search_command.as_deref();
    let fetch = settings.web_fetch_command.as_deref();
    let gateway = config.responses_gateway.is_some() || config.chat_gateway.is_some();
    let route = native_web_route(model, gateway);
    if python_only {
        use crate::sim::{Mutation, mutated};
        return match route {
            Ok(NativeWebRoute::Standalone) if search.is_none() || fetch.is_none() => {
                CodexWebMode::StandaloneNative
            }
            Ok(NativeWebRoute::Responses)
                if search.is_none() && !mutated(Mutation::PythonOnlyNativeSearch) =>
            {
                CodexWebMode::NativeResponsesSearch
            }
            _ => CodexWebMode::Disabled,
        };
    }
    if !enabled {
        CodexWebMode::Disabled
    } else if route == Ok(NativeWebRoute::Responses) && search.is_none() && fetch.is_none() {
        CodexWebMode::NativeResponsesSearch
    } else if (model.uses_responses_lite() || search.is_some() || fetch.is_some())
        && (search != Some(&[]) || fetch.is_some_and(|argv| !argv.is_empty()))
    {
        CodexWebMode::StandaloneCommand
    } else {
        CodexWebMode::Disabled
    }
}

#[derive(Clone)]
pub(crate) struct SessionTools {
    pub(crate) selected: nanocode_tool_host::Tools,
    pub(crate) transient: bool,
}

impl SessionTools {
    pub(crate) fn runtime(
        &self,
        workspace: &str,
        config: &crate::client::ModelConfig,
        context: &crate::agent::ContextSource,
    ) -> nanocode_tool_host::runtime::ToolRuntime {
        let runtime = tool_runtime(
            context.working_directory().unwrap_or(workspace),
            config,
            &self.selected,
            std::sync::Arc::clone(context.session_context()),
        );
        #[cfg(not(target_family = "wasm"))]
        let runtime = runtime.with_execution_denied(self.transient);
        runtime
    }
}

pub fn tool_runtime(
    workspace: impl AsRef<std::path::Path>,
    config: &crate::client::tower::ResponsesServiceConfig,
    tools: &nanocode_tool_host::Tools,
    session_context: std::sync::Arc<nanocode_home::SessionContext>,
) -> nanocode_tool_host::runtime::ToolRuntime {
    let workspace = workspace.as_ref();
    let settings = &session_context.settings;
    let tools = match tools.background_jobs_enabled()
        && settings.disable_background_tasks_tool != Some(true)
    {
        true => tools.clone(),
        false => tools
            .clone()
            .with_code_mode_policy(code_mode_policy::jobs_hidden_policy()),
    };
    let tools = match config.supports_audio_input() {
        true => tools,
        false => tools.with_code_mode_policy(code_mode_policy::audio_hidden_policy()),
    };
    let tools = match config.supports_pdf_input() {
        true => tools,
        false => tools.with_code_mode_policy(code_mode_policy::pdf_hidden_policy()),
    };
    let tools = tools
        .with_code_mode_policy(code_mode_policy::standard_tool_policy())
        .with_output_budget(CODE_MODE_OUTPUT_TOKENS);
    let tools = tools.with_full_exec_description();
    let up_next = up_next::offered(config.model);
    let web_mode = codex_web_mode(tools.web_search_enabled(), config, config.model, settings);
    let hosted = tools.has_code_mode_host();
    if hosted && web_mode != CodexWebMode::StandaloneNative {
        return nanocode_tool_host::runtime::ToolRuntime::new_with_tools(
            workspace,
            up_next::handlers(up_next),
            &tools,
            session_context,
        );
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let tools = if !hosted && tools.workspace_enabled() && tools.workspace_source().is_none() {
            let context = std::sync::Arc::clone(&session_context);
            let source = match tools.background_jobs_enabled() {
                true => WorkspaceTools::with_jobs(workspace, context),
                false => WorkspaceTools::new(workspace, context),
            };
            tools.with_workspace_source(source.into_source())
        } else {
            tools
        };
        let standalone_search = matches!(
            web_mode,
            CodexWebMode::StandaloneNative | CodexWebMode::StandaloneCommand
        );
        let image = !hosted && tools.image_generation_enabled();
        let mut handlers = if standalone_search || image {
            nanocode_tls::install_default_rustls_crypto_provider();
            handlers(
                standalone_search.then(|| WebSearchConfig {
                    endpoint: config.search_endpoint(),
                    auth: config.auth.clone(),
                    http_layer: config.http_layer.clone(),
                }),
                image.then(|| ImageGenerationConfig {
                    api_base_url: config.api_base_url.clone(),
                    auth: config.auth.clone(),
                    save_root: workspace.to_path_buf(),
                    http_layer: config.http_layer.clone(),
                }),
                tools
                    .remote_http_client()
                    .unwrap_or_else(nanocode_http::client),
                std::sync::Arc::clone(&session_context),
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
        if !hosted
            && tools.workspace_enabled()
            && !settings.is_tool_hidden(StandardTool::UpdatePlan.name())
        {
            handlers.push(std::sync::Arc::new(standard::UpdatePlanTool::new()));
        }
        handlers.extend(up_next::handlers(up_next));
        nanocode_tool_host::runtime::ToolRuntime::new_with_tools(
            workspace,
            handlers,
            &tools,
            session_context,
        )
    }
    #[cfg(target_family = "wasm")]
    {
        nanocode_tool_host::runtime::ToolRuntime::new_with_tools(
            workspace,
            up_next::handlers(up_next),
            &tools,
            session_context,
        )
    }
}

#[cfg(not(target_family = "wasm"))]
pub fn handlers(
    web: Option<WebSearchConfig>,
    image: Option<ImageGenerationConfig>,
    client: nanocode_http::Client,
    session_context: std::sync::Arc<nanocode_home::SessionContext>,
) -> Vec<std::sync::Arc<dyn Tool>> {
    let mut tools: Vec<std::sync::Arc<dyn Tool>> = Vec::new();
    if let Some(config) = web {
        tools.push(std::sync::Arc::new(
            web_search::WebSearchHandler::with_client(config, client.clone(), session_context),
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
    settings: &nanocode_home::SessionSettings,
) -> Result<nanocode_tool_host::Tools, nanocode_tool_host::ToolsBuildError> {
    if tools.has_code_mode_host() {
        return tools.with_builtin_names(std::iter::empty::<Box<str>>());
    }
    let names = [
        (tools.workspace_enabled(), StandardTool::ExecCommand.name()),
        (tools.workspace_enabled(), StandardTool::WriteStdin.name()),
        (tools.workspace_enabled(), StandardTool::UpdatePlan.name()),
        (tools.workspace_enabled(), StandardTool::ApplyPatch.name()),
        (tools.workspace_enabled(), StandardTool::ViewImage.name()),
        (tools.workspace_enabled(), StandardTool::ViewAudio.name()),
        (tools.workspace_enabled(), StandardTool::ViewPdf.name()),
        (tools.web_search_enabled(), "web__run"),
        (tools.image_generation_enabled(), "image_gen__imagegen"),
    ];
    tools.with_builtin_names(
        names.into_iter().filter_map(|(enabled, name)| {
            (enabled && !settings.is_tool_hidden(name)).then_some(name)
        }),
    )
}

#[doc(hidden)]
pub fn check_full_exec_description_for_sim(
    headless: bool,
    session_context: std::sync::Arc<nanocode_home::SessionContext>,
) -> Result<(), String> {
    let mut config = crate::client::ModelConfig::for_sim(crate::client::Model::Sol62);
    config.headless = headless;
    config.codesign = true;
    let runtime = tool_runtime(
        std::path::Path::new("."),
        &config,
        &nanocode_tool_host::Tools::default(),
        session_context,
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

    fn context() -> std::sync::Arc<nanocode_home::SessionContext> {
        std::sync::Arc::new(nanocode_home::SessionContext::new(
            std::env::temp_dir(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        ))
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn embedded_contract_restricts_local_and_promoted_host_adapters() {
        use nanocode_tool_host::{
            ToolDefinition, Tools,
            embedded::{
                CodeModeExecution, CodeModeHost, CodeModeHostError, EmbeddedToolMode, HostFuture,
            },
        };

        use nanocode_code_mode::remote::{CodeModeExecutors, ExecutorSelection};
        use std::sync::Arc;

        struct Host(EmbeddedToolMode);

        impl CodeModeHost for Host {
            fn tool_mode(&self) -> EmbeddedToolMode {
                self.0
            }

            fn tool_definitions(&self, _: &str) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
                Ok(vec![
                    ToolDefinition::function("image_gen__imagegen", "image", serde_json::json!({})),
                    ToolDefinition::function("lookup", "lookup", serde_json::json!({}))
                        .with_deferred_loading(),
                ])
            }

            fn execute<'a>(
                &'a self,
                source: &'a str,
                _: ToolContext<'a>,
            ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
                assert_eq!(source, "print(1)");
                Box::pin(async {
                    Ok(CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text("1".into()),
                        success: true,
                        nested_calls: Vec::new(),
                        notifications: Vec::new(),
                        truncated: false,
                        provider_media: false,
                    })
                })
            }
        }

        let config = crate::client::ModelConfig::for_sim(crate::client::Model::Luna);
        let web = || {
            web_search::WebSearchHandler::with_client(
                WebSearchConfig {
                    endpoint: config.search_endpoint(),
                    auth: config.auth.clone(),
                    http_layer: None,
                },
                nanocode_http::client(),
                context(),
            )
        };
        let execute = |runtime: &nanocode_tool_host::runtime::ToolRuntime| {
            let context = ToolContext::new("model", "test", "call", &[], CODE_MODE_OUTPUT_TOKENS);
            let result = nanocode_executor::Builder::new_current_thread()
                .build()
                .unwrap()
                .block_on(runtime.execute_code("print(1)", context))
                .unwrap();
            assert!(result.success, "{:?}", result.output);
        };
        for mode in [
            EmbeddedToolMode::Direct,
            EmbeddedToolMode::Code,
            EmbeddedToolMode::CodeOnly,
        ] {
            let tools = Tools::builder()
                .code_mode_host(Host(mode))
                .tool(web())
                .direct_code_tools(["image_gen__imagegen".into()])
                .build()
                .expect("embedded tools");
            let runtime = tool_runtime(".", &config, &tools, context());
            let (direct, nested) =
                crate::__private::try_model_contract(&runtime, "test").expect("embedded contract");
            assert_eq!(
                runtime.can_call_direct("lookup"),
                mode != EmbeddedToolMode::CodeOnly
            );
            if mode != EmbeddedToolMode::Direct {
                execute(&runtime);
            }
            for adapter in ["image_gen__imagegen", "web__run"] {
                assert!(!direct.iter().any(|tool| tool.name() == adapter));
                assert!(!runtime.can_call_direct(adapter));
                assert_eq!(
                    nested.iter().any(|(_, name)| name == adapter),
                    mode != EmbeddedToolMode::Direct && adapter == "image_gen__imagegen"
                );
            }
        }
        for local_web in [true, false] {
            let executors = CodeModeExecutors::new();
            executors.insert("hand", Arc::new(Host(EmbeddedToolMode::Code)));
            executors.select_prompt_hand("test", Some("hand"));
            let builder = Tools::builder()
                .without_defaults()
                .code_mode_executors(executors.clone());
            let tools = if local_web {
                builder.tool(web())
            } else {
                builder
            }
            .build()
            .unwrap();
            let runtime = tool_runtime(".", &config, &tools, context());
            execute(&runtime);
            let (direct, nested) = crate::__private::try_model_contract(&runtime, "test").unwrap();
            assert!(nested.iter().any(|(_, name)| name == "image_gen__imagegen"));
            assert!(!nested.iter().any(|(_, name)| name == "web__run"));
            let python = direct.iter().find(|tool| tool.name() == "python").unwrap();
            let description = serde_json::to_value(python).unwrap();
            assert!(
                !description["description"]
                    .as_str()
                    .unwrap()
                    .contains("web__run")
            );
            executors.select("test", Some(ExecutorSelection::Local));
            let (_, nested) = crate::__private::try_model_contract(&runtime, "test").unwrap();
            assert_eq!(nested.iter().any(|(_, name)| name == "web__run"), local_web);
            assert!(!nested.iter().any(|(_, name)| name == "image_gen__imagegen"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn embedded_local_promotion_preserves_nested_access() {
        use nanocode_tool_host::{
            ToolDefinition, ToolExposure, Tools,
            code_mode::LocalCells,
            contract::ToolCollection as _,
            embedded::{
                CodeModeExecution, CodeModeHost, CodeModeHostError, CodeModeObserver, HostFuture,
            },
        };
        use std::sync::Arc;

        struct Host(LocalCells);

        impl CodeModeHost for Host {
            fn supports_local_tools(&self, session_id: &str) -> bool {
                self.0.supports_local_tools(session_id)
            }

            fn tool_definitions(&self, _: &str) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
                Ok(Vec::new())
            }

            fn execute<'a>(
                &'a self,
                source: &'a str,
                context: ToolContext<'a>,
            ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
                self.0.execute(source, context)
            }

            fn execute_with_local_tools<'a>(
                &'a self,
                source: &'a str,
                context: ToolContext<'a>,
                tools: Vec<Arc<dyn Tool>>,
                observer: Option<&'a mut dyn CodeModeObserver>,
            ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
                self.0
                    .execute_with_local_tools(source, context, tools, observer)
            }
        }

        #[tool(description = "Return the command")]
        async fn exec_command(cmd: String) -> std::io::Result<String> {
            Ok(cmd)
        }

        #[tool(name = "web__run", description = "Return the query")]
        async fn search(query: String) -> std::io::Result<String> {
            Ok(query)
        }

        let mut session_context = nanocode_home::SessionContext::from_process_env(
            std::env::temp_dir(),
            nanocode_home::SessionSettings::default(),
            nanocode_home::SessionShell::Disabled,
            Some(Arc::new(|_, _| Ok(()))),
        );
        session_context.pyrepl = nanocode_code_mode::code_mode::pyrepl::discover_pyrepl_bin(
            &session_context.environment,
        )
        .map(|executable| nanocode_home::Python {
            worker: nanocode_home::PythonWorker {
                executable,
                arguments: Vec::new(),
                lease: nanocode_home::PythonLease::Session,
            },
            host: Arc::new(nanocode_process::NativePythonHost),
        });
        let session_context = Arc::new(session_context);

        let tools = Tools::builder()
            .exposure(ToolExposure::CodeModeOnly)
            .direct_code_tools(["exec_command".into(), "web__run".into()])
            .code_mode_host(Arc::new(Host(LocalCells::new(Arc::clone(
                &session_context,
            )))))
            .tool(search)
            .build()
            .unwrap()
            .add_shared_tool(Arc::new(exec_command))
            .unwrap();
        let config = crate::client::ModelConfig::for_sim(crate::client::Model::Luna);
        let runtime = tool_runtime(".", &config, &tools, Arc::clone(&session_context));
        let session = nanocode_platform::uuid_v4().to_string();
        let (direct, nested) = crate::__private::try_model_contract(&runtime, &session).unwrap();
        assert!(direct.iter().any(|tool| tool.name() == "python"));
        for (name, allowed) in [("exec_command", true), ("web__run", false)] {
            assert_eq!(direct.iter().any(|tool| tool.name() == name), allowed);
            assert_eq!(runtime.can_call_direct(name), allowed);
            assert!(nested.iter().any(|(_, tool)| tool == name));
        }
        let context = ToolContext::new("model", &session, "call", &[], CODE_MODE_OUTPUT_TOKENS);
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let input = ToolInput::Function(
                    serde_json::value::to_raw_value(&serde_json::json!({"cmd":"ok"})).unwrap(),
                );
                assert!(
                    runtime
                        .execute_tool("exec_command", input, context)
                        .await
                        .unwrap()
                        .success
                );
                let run = runtime
                    .execute_code("print(tools.web__run(query='fixture'))", context)
                    .await
                    .unwrap();
                nanocode_code_mode::code_mode::pyrepl::retire_lease(&session_context, &session)
                    .unwrap();
                assert!(run.success, "{:?}", run.output);
                assert!(run.nested_calls.is_empty());
                assert!(
                    serde_json::json!(run.output)
                        .to_string()
                        .contains("fixture")
                );
            });
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn direct_tool_selection_cannot_promote_local_adapters() {
        use nanocode_tool_host::{ToolExposure, Tools};

        let config = crate::client::ModelConfig::for_sim(crate::client::Model::Luna);
        for exposure in [ToolExposure::DirectOnly, ToolExposure::CodeModeOnly] {
            let tools = Tools::builder()
                .exposure(exposure)
                .direct_code_tools(
                    ["image_gen__imagegen", "web__run", "exec_command"].map(String::from),
                )
                .build()
                .expect("valid tool selection");
            let runtime = tool_runtime(".", &config, &tools, context());
            let (direct, nested) = crate::__private::try_model_contract(&runtime, "test")
                .expect("codex model contract");
            let names: Vec<_> = direct.iter().map(|tool| tool.name()).collect();
            assert!(names.contains(&"exec_command"));
            assert!(!names.contains(&"image_gen"));
            assert!(!names.contains(&"web"));
            for adapter in ["image_gen__imagegen", "web__run"] {
                assert_eq!(
                    nested.iter().any(|(_, name)| name == adapter),
                    exposure == ToolExposure::CodeModeOnly
                );
            }
        }
    }

    #[test]
    fn codex_advertises_native_python_tool_with_no_js_exec() {
        let config = crate::client::ModelConfig::for_sim(crate::client::Model::Sol62);
        let runtime = tool_runtime(
            std::path::Path::new("."),
            &config,
            &nanocode_tool_host::Tools::default(),
            context(),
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
