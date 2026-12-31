use std::{borrow::Cow, collections::HashMap, path::PathBuf, sync::Arc, time::Duration};

use nanocode_sync::Swap;

use nanocode_tools::{Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput};

use super::{
    CodeModeExecution, CodeModeHost, CodeModeHostError, CodeModeObserver, EmbeddedToolMode,
    OwnedToolContext,
};
use crate::{ToolExposure, Tools};

fn order_model_specs(
    mut direct: Vec<ToolDefinition>,
    mut code: Vec<ToolDefinition>,
    prefer_direct: bool,
) -> Vec<ToolDefinition> {
    if prefer_direct {
        direct.append(&mut code);
        direct
    } else {
        code.append(&mut direct);
        code
    }
}

pub struct EmbeddedToolRuntime {
    #[cfg(not(target_family = "wasm"))]
    pub(crate) providers: Vec<Arc<dyn nanocode_tool_provider::DynamicToolProvider>>,
    #[cfg(not(target_family = "wasm"))]
    provider_exclusions: Option<std::collections::HashSet<String>>,
    working_directory: Arc<str>,
    host: Option<Arc<dyn CodeModeHost>>,
    session_id: Option<Arc<str>>,
    context: Option<Arc<nanocode_home::SessionContext>>,
    local: Vec<LocalTool>,
    host_tools: Swap<HashMap<String, bool>>,
    policies: Vec<Arc<dyn crate::CodeModeToolPolicy>>,
    cell_preempted: nanocode_sync::watch::Sender<bool>,
    recovery: Option<Arc<dyn crate::ToolRecovery>>,
    before_tool: Option<crate::BeforeTool>,
    effect_gate: Option<Arc<dyn crate::effects::EffectGate>>,
    brief: Arc<[String]>,
    full: Option<Arc<[String]>>,
    also_direct: Arc<[String]>,
    layout: crate::code_mode_description::ExecLayout,
    text_pins: Option<Arc<dyn crate::TextPins>>,
    python_environment_note: Option<Arc<str>>,
    cell_yield: Option<Duration>,
    python_policy: Result<(), &'static str>,
    output_budget: Option<usize>,
    full_exec_description: bool,
    mode: Option<EmbeddedToolMode>,
    prefer_direct: bool,
    tool_settings: nanocode_tool_contracts::ToolSettings,
    web_search: bool,
}

struct LocalTool {
    name: Arc<str>,
    handler: Arc<dyn Tool>,
    exposure: ToolExposure,
}

#[cfg(not(target_family = "wasm"))]
struct ProvidedTool {
    provider: Arc<dyn nanocode_tool_provider::DynamicToolProvider>,
    definition: ToolDefinition,
}

#[cfg(not(target_family = "wasm"))]
impl Tool for ProvidedTool {
    fn definition(&self) -> ToolDefinition {
        self.definition.clone()
    }

    fn execute<'a, 'b, 'call>(
        &'a self,
        input: ToolInput,
        context: ToolContext<'b>,
    ) -> super::HostFuture<'call, crate::ToolResult>
    where
        'a: 'call,
        'b: 'call,
        Self: 'call,
    {
        Box::pin(async move {
            let name = self.definition.name();
            if self.provider.contains(name)
                && let Some(output) = self
                    .provider
                    .execute(name, input.decode_json()?, context)
                    .await
            {
                return Ok(output);
            }
            Ok(ToolOutput::error(format!(
                "unsupported nested tool call: {name}"
            )))
        })
    }
}

#[derive(Clone, Default)]
pub struct EmbeddedToolRuntimeControl {
    host: Option<Arc<dyn CodeModeHost>>,
    session_id: Option<Arc<str>>,
    cell_preempted: nanocode_sync::watch::Sender<bool>,
}

const fn deferred(tool: &ToolDefinition) -> bool {
    matches!(
        tool,
        ToolDefinition::ToolSearch { .. }
            | ToolDefinition::Function {
                defer_loading: Some(true),
                ..
            }
            | ToolDefinition::Custom {
                defer_loading: Some(true),
                ..
            }
    )
}

fn hosted(host: Option<&Arc<dyn CodeModeHost>>) -> Option<&Arc<dyn CodeModeHost>> {
    host.filter(|_| crate::selection::code_mode_hosts())
}

impl EmbeddedToolRuntime {
    fn host(&self) -> Option<&Arc<dyn CodeModeHost>> {
        hosted(self.host.as_ref())
    }

    pub fn new(workspace: impl Into<PathBuf>, builtin_tools: Vec<Arc<dyn Tool>>) -> Self {
        let workspace = workspace.into();
        Self {
            #[cfg(not(target_family = "wasm"))]
            providers: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            provider_exclusions: None,
            working_directory: Arc::from(workspace.to_string_lossy().into_owned()),
            host: None,
            session_id: None,
            context: None,
            local: builtin_tools
                .into_iter()
                .map(|handler| LocalTool {
                    name: Arc::from(handler.definition().name()),
                    handler,
                    exposure: ToolExposure::default(),
                })
                .collect(),
            host_tools: Swap::default(),
            policies: Vec::new(),
            cell_preempted: nanocode_sync::watch::Sender::default(),
            recovery: None,
            before_tool: None,
            effect_gate: None,
            brief: Arc::from([]),
            full: None,
            also_direct: Arc::from([]),
            layout: crate::code_mode_description::ExecLayout::default(),
            text_pins: None,
            python_environment_note: None,
            cell_yield: None,
            python_policy: Ok(()),
            output_budget: None,
            full_exec_description: true,
            mode: None,
            prefer_direct: false,
            tool_settings: nanocode_tool_contracts::ToolSettings::DEFAULT,
            web_search: false,
        }
    }

    #[must_use]
    pub const fn web_search_enabled(&self) -> bool {
        self.web_search
    }

    const fn stamp<'call>(&self, context: ToolContext<'call>) -> ToolContext<'call> {
        if self.tool_settings.is_default() {
            context
        } else {
            context.with_tool_settings(self.tool_settings)
        }
    }

    #[must_use]
    pub fn new_with_tools(
        workspace: impl Into<PathBuf>,
        builtin_tools: Vec<Arc<dyn Tool>>,
        tools: &Tools,
        #[cfg(target_family = "wasm")] context: Arc<nanocode_home::SessionContext>,
    ) -> Self {
        let runtime = Self::new(workspace, builtin_tools);
        #[cfg(target_family = "wasm")]
        {
            let (tools, python_only) = tools.scoped(&context);
            runtime.with_tools(&tools, python_only, Some(context))
        }
        #[cfg(not(target_family = "wasm"))]
        runtime.with_tools(tools, false, None)
    }

    pub(crate) fn with_tools(
        mut self,
        tools: &Tools,
        python_only: bool,
        context: Option<Arc<nanocode_home::SessionContext>>,
    ) -> Self {
        self.context = context;
        if let Some(context) = &self.context {
            let settings = &context.settings;
            self.local
                .retain(|tool| !settings.is_tool_hidden(&tool.name));
            self.python_environment_note = settings.python_environment_note().map(Arc::from);
        }
        #[cfg(not(target_family = "wasm"))]
        self.providers.clone_from(&tools.providers);
        self.host.clone_from(&tools.embedded_host);
        self.session_id.clone_from(&tools.embedded_session_id);
        if let (Some(host), Some(id)) = (self.host(), &self.session_id) {
            host.bind_brain_web(id, python_only);
        }
        self.policies = tools.code_mode_policies();
        self.recovery = tools.recovery();
        self.before_tool = tools.before_tool();
        self.effect_gate = tools.effect_gate();
        self.brief = Arc::clone(&tools.brief_code_tools);
        self.full.clone_from(&tools.full_code_tools);
        self.also_direct = Arc::clone(&tools.direct_code_tools);
        self.layout.clone_from(&tools.code_tools_layout);
        self.text_pins.clone_from(&tools.text_pins);
        self.cell_yield = tools.cell_yield;
        self.python_policy = tools.python_policy();
        self.output_budget = tools.output_budget();
        self.full_exec_description = tools.full_exec_description;
        self.mode = if python_only {
            Some(EmbeddedToolMode::CodeOnly)
        } else {
            (tools.exposure() == ToolExposure::DirectOnly).then_some(EmbeddedToolMode::Direct)
        };
        self.prefer_direct = tools.prefers_direct();
        self.tool_settings = tools.tool_settings();
        self.web_search = tools.web_search_enabled();
        for tool in &mut self.local {
            tool.exposure = tools.exposure();
        }
        self.local
            .extend(tools.registered.iter().map(|registered| LocalTool {
                name: Arc::from(registered.handler.definition().name()),
                handler: Arc::clone(&registered.handler),
                exposure: registered.exposure.unwrap_or_else(|| tools.exposure()),
            }));
        #[cfg(not(target_family = "wasm"))]
        if !self.providers.is_empty()
            && tools.exposure().is_available_in_code_mode()
            && self
                .session_id
                .as_deref()
                .is_some_and(|id| self.supports_locals(id))
        {
            tools.start_providers();
            self.provider_exclusions = Some(tools.excluded_code_tools.clone());
            for handler in tools.provider_direct.iter().chain(&tools.provider_code) {
                let name: Arc<str> = Arc::from(handler.definition().name());
                if !tools.excluded_code_tools.contains(&*name) && !self.hidden_by_policy(&name) {
                    self.local.push(LocalTool {
                        name,
                        handler: Arc::clone(handler),
                        exposure: ToolExposure::CodeModeOnly,
                    });
                }
            }
        }
        for tool in &mut self.local {
            tool.exposure = crate::policy::effective_exposure(
                &self.policies,
                &self.also_direct,
                &tool.name,
                tool.exposure,
            );
        }
        if let Some(holds) = tools.holds() {
            for tool in &mut self.local {
                tool.handler = holds.wrap(Arc::clone(&tool.handler));
            }
        }
        self
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn without_before_tool(mut self) -> Self {
        self.before_tool = None;
        self
    }

    #[must_use]
    pub fn carries_barrier(&self) -> bool {
        self.host().is_some_and(|host| host.carries_barrier())
    }

    #[must_use]
    pub const fn default_shell_name(&self) -> &'static str {
        "python"
    }

    #[must_use]
    pub fn working_directory(&self) -> &str {
        &self.working_directory
    }

    #[must_use]
    pub fn context_shell(&self) -> Arc<str> {
        match (self.host(), &self.session_id) {
            (Some(host), Some(session_id)) => host
                .shell(session_id)
                .map_or_else(|| Arc::from(self.default_shell_name()), Arc::from),
            _ => Arc::from(self.default_shell_name()),
        }
    }

    #[must_use]
    pub fn context_directory(&self) -> Arc<str> {
        match (self.host(), &self.session_id) {
            (Some(host), Some(session_id)) => host
                .working_directory(session_id)
                .map_or_else(|| Arc::clone(&self.working_directory), Arc::from),
            _ => Arc::clone(&self.working_directory),
        }
    }

    #[must_use]
    pub fn control(&self) -> EmbeddedToolRuntimeControl {
        EmbeddedToolRuntimeControl {
            host: self.host().cloned(),
            session_id: self.session_id.clone(),
            cell_preempted: self.cell_preempted.clone(),
        }
    }

    #[must_use]
    pub fn model_specs(&self, session_id: &str) -> Vec<ToolDefinition> {
        self.model_contract(session_id).0
    }

    pub fn try_model_specs(&self, session_id: &str) -> Result<Vec<ToolDefinition>, String> {
        self.try_model_contract(session_id)
            .map(|(definitions, _)| definitions)
    }

    pub(crate) fn install_specs(
        &self,
        session_id: &str,
        mcp_description_override: Option<&str>,
    ) -> Result<Vec<ToolDefinition>, String> {
        match mcp_description_override {
            Some(lines) => self
                .render_contract(session_id, Some(lines))
                .map(|(specs, _)| specs),
            None => self.try_model_specs(session_id),
        }
    }

    #[cfg(target_family = "wasm")]
    #[must_use]
    pub const fn hand_changed(&self) -> bool {
        false
    }

    #[cfg(target_family = "wasm")]
    pub fn render_specs(
        &self,
        session_id: &str,
        mcp_description_override: Option<&str>,
    ) -> Result<Vec<ToolDefinition>, String> {
        self.render_contract(session_id, mcp_description_override)
            .map(|(specs, _)| specs)
    }

    pub(crate) fn model_contract(
        &self,
        session_id: &str,
    ) -> (Vec<ToolDefinition>, Vec<(String, String)>) {
        let definitions =
            self.host()
                .map_or_else(Vec::new, |host| match host.tool_definitions(session_id) {
                    Ok(definitions) => definitions,
                    Err(error) => {
                        nanocode_trace::warn!(
                            target: "nanocode_code_mode",
                            %error,
                            "embedded Code Mode tool discovery failed"
                        );
                        Vec::new()
                    }
                });
        self.assemble_model_contract(
            session_id,
            definitions,
            self.current_host_binding(session_id)
                .as_ref()
                .map(|v| v.lines.as_str()),
        )
    }

    pub fn current_host_binding(&self, session_id: &str) -> Option<crate::StagedToolDescription> {
        #[cfg(not(target_family = "wasm"))]
        return self
            .providers
            .iter()
            .find_map(|p| p.current_host_binding(session_id));
        #[cfg(target_family = "wasm")]
        {
            let _ = session_id;
            None
        }
    }

    pub(crate) fn try_model_contract(
        &self,
        session_id: &str,
    ) -> Result<crate::ModelContract, String> {
        self.render_contract(
            session_id,
            self.current_host_binding(session_id)
                .as_ref()
                .map(|v| v.lines.as_str()),
        )
    }

    pub(crate) fn render_contract(
        &self,
        session_id: &str,
        mcp_description_override: Option<&str>,
    ) -> Result<crate::ModelContract, String> {
        let mode = self.tool_mode();
        let definitions = match self.host() {
            Some(host) => host
                .tool_definitions(session_id)
                .map_err(|error| error.to_string())?,
            None => Vec::new(),
        };
        let (specs, nested) =
            self.assemble_model_contract(session_id, definitions, mcp_description_override);
        if mode == EmbeddedToolMode::Direct
            && specs.is_empty()
            && self
                .host()
                .is_some_and(|host| host.requires_hand(session_id))
        {
            return Err(
                "hand selected for this session exposes no callable tools; nothing was dispatched"
                    .to_owned(),
            );
        }
        Ok((specs, nested))
    }

    fn assemble_model_contract(
        &self,
        session_id: &str,
        mut definitions: Vec<ToolDefinition>,
        mcp_description_override: Option<&str>,
    ) -> (Vec<ToolDefinition>, Vec<(String, String)>) {
        let mode = self.tool_mode();
        definitions.retain(|definition| {
            !self.hidden_host_tool(definition.name())
                && !self
                    .local
                    .iter()
                    .any(|tool| tool.name.as_ref() == definition.name())
        });
        self.host_tools
            .store(Arc::new(self.host_catalog(&definitions)));
        if mode == EmbeddedToolMode::Direct {
            definitions.retain(|tool| self.host_exposure(mode, tool.name()).is_direct());
            definitions.extend(
                self.local
                    .iter()
                    .filter(|tool| tool.exposure.is_direct())
                    .map(|tool| tool.handler.definition()),
            );
            if !crate::sim::mutated(crate::sim::Mutation::DirectToolsUnsorted) {
                let (mut tool_search, mut regular): (Vec<_>, Vec<_>) =
                    definitions.into_iter().partition(|definition| {
                        matches!(definition, ToolDefinition::ToolSearch { .. })
                    });
                crate::code_mode_order::sort_definitions(&mut regular);
                crate::code_mode_order::sort_definitions(&mut tool_search);
                regular.append(&mut tool_search);
                definitions = regular;
            }
            return (definitions, Vec::new());
        }
        if mode == EmbeddedToolMode::CodeOnly {
            definitions = definitions
                .into_iter()
                .map(|definition| match definition {
                    ToolDefinition::ToolSearch {
                        description,
                        parameters,
                        ..
                    } => ToolDefinition::function(
                        "tool_search",
                        format!("{description} Invoke tools.tool_search inside exec; discovered tools become callable in the next exec cell."),
                        parameters,
                    ),
                    definition => definition,
                })
                .collect();
        }
        let mut direct_definitions = Vec::new();
        let mut code_mode_definitions = Vec::new();
        for definition in definitions {
            match self.host_exposure(mode, definition.name()) {
                ToolExposure::DirectOnly => direct_definitions.push(definition),
                ToolExposure::CodeModeOnly => code_mode_definitions.push(definition),
                ToolExposure::DirectAndCodeMode => {
                    direct_definitions.push(definition.clone());
                    code_mode_definitions.push(definition);
                }
                ToolExposure::Hidden => {}
            }
        }
        code_mode_definitions.extend(self.nested_locals(session_id).map(|tool| {
            crate::description_override(tool.handler.definition(), mcp_description_override)
        }));
        crate::code_mode_order::sort_definitions(&mut code_mode_definitions);
        let has_deferred_tools = direct_definitions
            .iter()
            .chain(&code_mode_definitions)
            .any(deferred);
        let code_mode_definitions = code_mode_definitions
            .into_iter()
            .map(|definition| crate::policy::code_mode_definition(&self.policies, definition))
            .collect::<Vec<_>>();
        let prefer_direct = self.prefer_direct && mode != EmbeddedToolMode::CodeOnly;
        if !prefer_direct {
            direct_definitions = direct_definitions
                .into_iter()
                .map(|definition| {
                    crate::policy::augment_direct_definition(&self.policies, definition)
                })
                .collect();
        }
        direct_definitions.extend(
            self.local
                .iter()
                .filter(|tool| tool.exposure.is_direct() && mode != EmbeddedToolMode::CodeOnly)
                .map(|tool| tool.handler.definition()),
        );
        if !crate::sim::mutated(crate::sim::Mutation::DirectToolsUnsorted) {
            let (mut tool_search, mut regular): (Vec<_>, Vec<_>) = direct_definitions
                .into_iter()
                .partition(|definition| matches!(definition, ToolDefinition::ToolSearch { .. }));
            crate::code_mode_order::sort_definitions(&mut regular);
            crate::code_mode_order::sort_definitions(&mut tool_search);
            regular.append(&mut tool_search);
            direct_definitions = regular;
        }
        let code_mode_tool_names = code_mode_definitions
            .iter()
            .map(|definition| {
                (
                    crate::code_mode_description::normalize_identifier(definition.name()),
                    definition.name().to_owned(),
                )
            })
            .collect();
        if prefer_direct && code_mode_definitions.is_empty() && !has_deferred_tools {
            return (direct_definitions, code_mode_tool_names);
        }
        let visible_definitions = code_mode_definitions
            .into_iter()
            .filter(|definition| !deferred(definition))
            .collect::<Vec<_>>();
        if self.host().is_some_and(|host| host.supports_cells()) {
            let (deferred, visible_definitions): (Vec<_>, Vec<_>) = visible_definitions
                .into_iter()
                .partition(|definition| definition.name().starts_with("mcp__"));
            let (brief, visible_definitions): (Vec<_>, Vec<_>) = visible_definitions
                .into_iter()
                .partition(|definition| match &self.full {
                    Some(full) => !full.iter().any(|name| name == definition.name()),
                    None => self.brief.iter().any(|name| name == definition.name()),
                });
            let summaries = brief.iter().map(summary).collect::<Vec<_>>();
            let python = crate::code_mode_spec::python_spec_for_session(
                prefer_direct,
                &visible_definitions,
                &summaries,
                has_deferred_tools || !deferred.is_empty(),
                mode == EmbeddedToolMode::CodeOnly,
                self.python_environment_note.as_deref(),
                self.context
                    .as_ref()
                    .and_then(|context| context.bash_timeout_ms()),
            );
            let mut model_definitions = vec![python];
            if let Some(pins) = &self.text_pins
                && !crate::sim::mutated(crate::sim::Mutation::CodeModePinsSkipped)
            {
                crate::pins::pin_code_mode(
                    pins.as_ref(),
                    &mut model_definitions,
                    &(
                        &visible_definitions,
                        &summaries,
                        &deferred,
                        has_deferred_tools,
                        mode == EmbeddedToolMode::CodeOnly,
                        self.python_environment_note.as_deref(),
                        self.full_exec_description,
                    ),
                    prefer_direct,
                );
            }
            let specs = order_model_specs(direct_definitions, model_definitions, prefer_direct);
            return (specs, code_mode_tool_names);
        }
        let mut model_definitions = vec![crate::code_mode_spec::python_spec_for_session(
            prefer_direct,
            &visible_definitions,
            &[],
            has_deferred_tools,
            mode == EmbeddedToolMode::CodeOnly,
            self.python_environment_note.as_deref(),
            self.context
                .as_ref()
                .and_then(|context| context.bash_timeout_ms()),
        )];
        if let Some(pins) = &self.text_pins
            && !crate::sim::mutated(crate::sim::Mutation::CodeModePinsSkipped)
        {
            crate::pins::pin_code_mode(
                pins.as_ref(),
                &mut model_definitions,
                &(
                    &visible_definitions,
                    has_deferred_tools,
                    mode == EmbeddedToolMode::CodeOnly,
                    self.python_environment_note.as_deref(),
                ),
                prefer_direct,
            );
        }
        let specs = order_model_specs(direct_definitions, model_definitions, prefer_direct);
        (specs, code_mode_tool_names)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn registered_code_mode_definitions(&self) -> Vec<ToolDefinition> {
        self.local
            .iter()
            .filter(|tool| tool.exposure.is_available_in_code_mode())
            .map(|tool| tool.handler.definition())
            .collect()
    }

    #[must_use]
    pub fn supports_parallel_tool_calls(&self, name: &str) -> bool {
        if name == crate::code_mode::PYTHON_TOOL_NAME {
            return false;
        }
        self.local
            .iter()
            .find(|tool| &*tool.name == name)
            .is_some_and(|tool| tool.handler.supports_parallel_tool_calls())
    }

    fn hidden_host_tool(&self, name: &str) -> bool {
        self.context
            .as_ref()
            .is_some_and(|context| context.settings.is_tool_hidden(name))
            || self.hidden_by_policy(name)
    }

    fn hidden_by_policy(&self, name: &str) -> bool {
        self.policies
            .iter()
            .any(|policy| policy.hidden_host_tool(name))
    }

    fn tool_mode(&self) -> EmbeddedToolMode {
        match self.host() {
            Some(host) => self.mode.unwrap_or_else(|| host.tool_mode()),
            None => EmbeddedToolMode::Direct,
        }
    }

    fn host_exposure(&self, mode: EmbeddedToolMode, name: &str) -> ToolExposure {
        let exposure = match mode {
            EmbeddedToolMode::Direct => ToolExposure::DirectOnly,
            EmbeddedToolMode::CodeOnly => return ToolExposure::CodeModeOnly,
            EmbeddedToolMode::Code
                if name == "tool_search"
                    || self
                        .policies
                        .iter()
                        .any(|policy| policy.direct_host_tool(name)) =>
            {
                ToolExposure::DirectOnly
            }
            EmbeddedToolMode::Code => ToolExposure::CodeModeOnly,
        };
        crate::policy::effective_exposure(&self.policies, &self.also_direct, name, exposure)
    }

    fn host_catalog(&self, definitions: &[ToolDefinition]) -> HashMap<String, bool> {
        definitions
            .iter()
            .filter(|tool| !self.hidden_host_tool(tool.name()))
            .map(|tool| (tool.name().to_owned(), deferred(tool)))
            .collect()
    }

    fn host_deferred(&self, name: &str) -> Option<bool> {
        if let Some(&deferred) = self.host_tools.load().get(name) {
            return Some(deferred);
        }
        let definitions = self
            .host()?
            .tool_definitions(self.session_id.as_deref()?)
            .ok()?;
        let catalog = self.host_catalog(&definitions);
        let found = catalog.get(name).copied();
        self.host_tools.store(Arc::new(catalog));
        found
    }

    #[must_use]
    pub fn can_call_direct(&self, name: &str) -> bool {
        let mode = self.tool_mode();
        if name == crate::code_mode::PYTHON_TOOL_NAME {
            return mode != EmbeddedToolMode::Direct;
        }
        if mode == EmbeddedToolMode::CodeOnly {
            return false;
        }
        if let Some(tool) = self.local.iter().find(|tool| tool.name.as_ref() == name) {
            return tool.exposure.is_direct();
        }
        self.host_deferred(name).is_some_and(|deferred| {
            self.host_exposure(mode, name).is_direct()
                || (deferred && !crate::policy::code_mode_only(&self.policies, name))
        })
    }

    #[must_use]
    pub fn is_code_only(&self) -> bool {
        self.tool_mode() == EmbeddedToolMode::CodeOnly
    }

    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.local.iter().any(|tool| tool.name.as_ref() == name)
            || self.host_deferred(name).is_some()
    }

    pub async fn close_session(&self, session_id: &str) {
        for policy in &self.policies {
            policy.close_session(session_id).await;
        }
    }

    pub async fn hand_notices(
        &self,
        session_id: &str,
        wait: Duration,
    ) -> Result<crate::embedded::JobNotices, CodeModeHostError> {
        match self.host() {
            Some(host) => host.notices(session_id, wait).await,
            None => Ok(crate::embedded::JobNotices::default()),
        }
    }

    #[allow(
        clippy::unused_async,
        reason = "matches the native tool-runtime contract"
    )]
    pub async fn execute_tool(
        &self,
        name: &str,
        input: ToolInput,
        context: ToolContext<'_>,
    ) -> Result<ToolOutput, CodeModeHostError> {
        if let Err(output) = crate::wait_before_tool(self.before_tool.as_ref()).await {
            return Ok(output);
        }
        if !self.can_call_direct(name) {
            return Ok(ToolOutput::error(format!(
                "unsupported direct tool call: {name}"
            )));
        }
        let context = self.stamp(context);
        crate::effects::gated(
            self.effect_gate.as_ref(),
            name,
            input,
            context,
            |input, context| self.run_tool(name, input, context),
        )
        .await
    }

    async fn run_tool(
        &self,
        name: &str,
        input: ToolInput,
        context: ToolContext<'_>,
    ) -> Result<ToolOutput, CodeModeHostError> {
        if let Some(tool) = self.local.iter().find(|tool| tool.name.as_ref() == name) {
            return Ok(tool
                .handler
                .execute(input, context)
                .await
                .unwrap_or_else(|error| ToolOutput::error(error.to_string())));
        }
        let Some(host) = self.host() else {
            return Ok(ToolOutput::error(format!(
                "tool `{name}` is unavailable because no embedded tool adapter is configured; no handler was invoked"
            )));
        };
        if self.mode != Some(EmbeddedToolMode::Direct)
            || host.tool_mode() == EmbeddedToolMode::Direct
        {
            return host.execute_tool(name, input, context).await;
        }
        match hand_input(name, input) {
            Ok(input) => host.call(name, input, context).await,
            Err(output) => Ok(output),
        }
    }

    pub async fn execute_code(
        &self,
        source: &str,
        context: ToolContext<'_>,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        let context = self.stamp(context);
        if let Some(stopped) =
            crate::wait_before_code(source, self.before_tool.as_ref(), &self.cell_preempted).await
        {
            return Ok(stopped);
        }
        let Some(host) = self.host() else {
            return Ok(code_mode_unavailable("exec"));
        };
        self.python_policy.map_err(CodeModeHostError::unsent)?;
        let source = Cow::Borrowed(source);
        let deferred = crate::effects::Deferred::new(self.effect_gate.as_ref(), context, &source);
        let hook = deferred.as_ref().map(crate::effects::Deferred::hook);
        let context = context.with_cell_gate(hook.as_ref());
        let source = &*self.budgeted(host, source, crate::code_mode_spec::source_budgeted);
        let execution = if let Some(tools) = self.cell_tools(context.session_id()) {
            host.adopt(context, tools.clone()).await;
            host.execute_with_local_tools(source, context, tools, None)
                .await
        } else {
            host.execute(source, context).await
        };
        crate::effects::ended(deferred.as_deref(), &execution).await;
        execution
    }

    pub async fn execute_code_with_updates(
        &self,
        source: &str,
        context: ToolContext<'_>,
        observer: &mut dyn CodeModeObserver,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        self.execute_code_owned_with_updates(
            source,
            OwnedToolContext::from_context(context),
            observer,
        )
        .await
    }

    pub async fn execute_code_owned(
        &self,
        source: &str,
        context: OwnedToolContext,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        self.execute_code(source, context.as_context()).await
    }

    pub async fn execute_code_owned_with_updates(
        &self,
        source: &str,
        context: OwnedToolContext,
        observer: &mut dyn CodeModeObserver,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        let context = if self.tool_settings.is_default() {
            context
        } else {
            context.with_tool_settings(self.tool_settings)
        };
        if let Some(stopped) =
            crate::wait_before_code(source, self.before_tool.as_ref(), &self.cell_preempted).await
        {
            return Ok(stopped);
        }
        let Some(host) = self.host() else {
            return Ok(code_mode_unavailable("exec"));
        };
        self.python_policy.map_err(CodeModeHostError::unsent)?;
        let source = Cow::Borrowed(source);
        let deferred =
            crate::effects::Deferred::new(self.effect_gate.as_ref(), context.as_context(), &source);
        let context = context.with_cell_gate(deferred.as_ref().map(crate::effects::Deferred::hook));
        let source = &*self.budgeted(host, source, crate::code_mode_spec::source_budgeted);
        let execution = if let Some(tools) = self.cell_tools(&context.session_id) {
            host.adopt(context.as_context(), tools.clone()).await;
            host.execute_with_local_tools(source, context.as_context(), tools, Some(observer))
                .await
        } else {
            host.execute_with_updates(source, context.as_context(), observer)
                .await
        };
        crate::effects::ended(deferred.as_deref(), &execution).await;
        execution
    }

    fn yielding<'a>(
        &self,
        host: &Arc<dyn CodeModeHost>,
        after: Option<Duration>,
        text: &'a str,
        name: fn(&'a str, Duration) -> Cow<'a, str>,
    ) -> Cow<'a, str> {
        match after {
            Some(after) if host.supports_cells() => name(text, after),
            _ => Cow::Borrowed(text),
        }
    }

    fn budgeted<'a>(
        &self,
        host: &Arc<dyn CodeModeHost>,
        text: Cow<'a, str>,
        name: fn(&str, usize) -> Cow<'_, str>,
    ) -> Cow<'a, str> {
        match self.output_budget {
            Some(tokens) if host.supports_cells() => match name(&text, tokens) {
                Cow::Owned(budgeted) => Cow::Owned(budgeted),
                Cow::Borrowed(_) => text,
            },
            _ => text,
        }
    }

    fn supports_locals(&self, session_id: &str) -> bool {
        self.tool_mode() != EmbeddedToolMode::Direct
            && self
                .host()
                .is_some_and(|host| host.supports_local_tools(session_id))
    }

    fn forwards_tool(&self, session_id: &str, name: &str) -> bool {
        name != nanocode_tools::MCP_DISPATCH_TOOL
            || self
                .host()
                .is_some_and(|host| host.forwards_mcp(session_id))
    }

    fn nested_locals<'a>(&'a self, session_id: &'a str) -> impl Iterator<Item = &'a LocalTool> {
        let supported = self.supports_locals(session_id);
        self.local.iter().filter(move |tool| {
            supported
                && tool.exposure.is_available_in_code_mode()
                && self.forwards_tool(session_id, &tool.name)
        })
    }

    fn cell_tools(&self, session_id: &str) -> Option<Vec<Arc<dyn Tool>>> {
        let tools: Vec<_> = self
            .nested_locals(session_id)
            .map(|tool| Arc::clone(&tool.handler))
            .collect();
        #[cfg(not(target_family = "wasm"))]
        let tools = if let Some(excluded) = &self.provider_exclusions
            && self.supports_locals(session_id)
        {
            let mut tools = tools;
            for provider in &self.providers {
                for definition in provider.available_definitions() {
                    let name = definition.name();
                    if !super::host_owned_name(name)
                        && self.forwards_tool(session_id, name)
                        && !excluded.contains(name)
                        && !self.hidden_by_policy(name)
                        && !self.local.iter().any(|tool| tool.name.as_ref() == name)
                        && !tools.iter().any(|tool| tool.definition().name() == name)
                        && !self.host_tools.load().contains_key(name)
                    {
                        tools.push(Arc::new(ProvidedTool {
                            provider: Arc::clone(provider),
                            definition,
                        }));
                    }
                }
            }
            tools
        } else {
            tools
        };
        (!tools.is_empty()).then_some(tools)
    }

    pub async fn abandon(&self, call_id: &str) -> Result<Option<ToolOutput>, String> {
        self.abandon_with_reason(call_id, None).await
    }

    pub async fn abandon_with_reason(
        &self,
        call_id: &str,
        reason: Option<String>,
    ) -> Result<Option<ToolOutput>, String> {
        crate::effects::abandon(self.effect_gate.as_deref(), call_id, reason).await
    }

    pub async fn recover_tool(&self, name: &str, context: ToolContext<'_>) -> Option<ToolOutput> {
        self.recovery
            .as_ref()?
            .recover(name, self.stamp(context))
            .await
    }

    pub async fn recover_code(
        &self,
        context: ToolContext<'_>,
    ) -> Result<Option<CodeModeExecution>, CodeModeHostError> {
        let context = self.stamp(context);
        match (self.host(), self.cell_tools(context.session_id())) {
            (Some(host), Some(tools)) => host.recover_with_local_tools(context, tools).await,
            (Some(host), None) => host.recover(context).await,
            (None, _) => Ok(None),
        }
    }

    pub async fn wait_for_code(
        &self,
        input: &str,
        context: ToolContext<'_>,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        self.wait_for_code_with_updates(input, context, &mut IgnoreUpdates)
            .await
    }

    pub async fn wait_for_code_with_updates(
        &self,
        input: &str,
        context: ToolContext<'_>,
        observer: &mut dyn CodeModeObserver,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        let context = self.stamp(context);
        let Some(host) = self.host() else {
            return Ok(code_mode_unavailable("wait"));
        };
        let input = self.yielding(
            host,
            self.cell_yield,
            input,
            crate::code_mode_spec::wait_yielding,
        );
        let input = &*self.budgeted(host, input, crate::code_mode_spec::wait_budgeted);
        if let Some(tools) = self.cell_tools(context.session_id()) {
            host.adopt(context, tools).await;
        }
        host.wait_with_updates(input, context, observer).await
    }
}

pub(crate) fn hand_input(name: &str, input: ToolInput) -> Result<serde_json::Value, ToolOutput> {
    match input {
        ToolInput::Freeform(input) => Ok(serde_json::Value::String(input)),
        input => serde_json::from_str(input.function_str().unwrap_or_default()).map_err(|error| {
            ToolOutput::error(format!(
                "failed to decode {name} arguments: {error}; nothing was dispatched"
            ))
        }),
    }
}

fn code_mode_unavailable(name: &str) -> CodeModeExecution {
    CodeModeExecution {
        cell: None,
        output: ToolOutput::error(format!(
            "`{name}` is unavailable because no embedded Code Mode adapter is configured; no code was executed"
        ))
        .output,
        success: false,
        nested_calls: Vec::new(),
        notifications: Vec::new(),
        truncated: false,
        provider_media: false,
    }
}

struct IgnoreUpdates;
impl CodeModeObserver for IgnoreUpdates {
    fn update(&mut self, _update: super::CodeModeUpdate<'_>) {}
}

impl EmbeddedToolRuntimeControl {
    fn host(&self) -> Option<&Arc<dyn CodeModeHost>> {
        hosted(self.host.as_ref())
    }

    #[must_use]
    pub fn quiet(&self) -> bool {
        match (self.host(), &self.session_id) {
            (Some(host), Some(session_id)) => host.quiet(session_id),
            (Some(_), None) => false,
            (None, _) => true,
        }
    }

    pub async fn preempt_turn(&self) {
        self.cell_preempted.send_replace(true);
        if let (Some(host), Some(session_id)) = (self.host(), &self.session_id)
            && let Err(error) = host.preempt_turn(session_id).await
        {
            nanocode_trace::warn!(target: "nanocode_tools", %error, "embedded Code Mode observation preemption failed");
        }
    }

    pub fn begin_turn(&self) {
        if !crate::sim::mutated(crate::sim::Mutation::BeginTurnKeepsPreempt) {
            self.cell_preempted.send_replace(false);
        }
        if let (Some(host), Some(session_id)) = (self.host(), &self.session_id) {
            host.begin_turn(session_id);
        }
    }

    pub fn settle_preempt(&self) {
        if !crate::sim::mutated(crate::sim::Mutation::PreemptLatchKept) {
            self.cell_preempted.send_replace(false);
        }
        if let (Some(host), Some(session_id)) = (self.host(), &self.session_id) {
            host.settle_preempt(session_id);
        }
    }

    pub async fn cancel_turn(&self) {
        if let (Some(host), Some(session_id)) = (self.host(), &self.session_id)
            && let Err(error) = host.cancel_turn(session_id).await
        {
            nanocode_trace::warn!(target: "nanocode_code_mode", %error, "embedded Code Mode turn cancellation failed");
        }
    }

    pub async fn detach_turn_with_updates(
        &self,
        observer: &mut (dyn FnMut(&str) -> Box<dyn CodeModeObserver> + Send),
    ) {
        if let (Some(host), Some(session_id)) = (self.host(), &self.session_id) {
            host.detach_turn(session_id, observer);
        }
    }

    pub async fn cancel_turn_with_updates(&self, observer: &mut dyn CodeModeObserver) {
        if let (Some(host), Some(session_id)) = (self.host(), &self.session_id)
            && let Err(error) = host.cancel_turn_with_updates(session_id, observer).await
        {
            nanocode_trace::warn!(target: "nanocode_code_mode", %error, "embedded Code Mode turn cancellation failed");
        }
    }

    pub async fn cancel_with_updates(&self, observer: &mut dyn CodeModeObserver) {
        if let (Some(host), Some(session_id)) = (self.host(), &self.session_id)
            && let Err(error) = host.cancel_with_updates(session_id, observer).await
        {
            nanocode_trace::warn!(target: "nanocode_code_mode", %error, "embedded Code Mode cancellation failed");
        }
    }

    pub async fn cancel(&self) {
        if let (Some(host), Some(session_id)) = (self.host(), &self.session_id)
            && let Err(error) = host.cancel(session_id).await
        {
            nanocode_trace::warn!(
                target: "nanocode_code_mode",
                %error,
                "embedded Code Mode cancellation failed"
            );
        }
    }
}

fn summary(definition: &ToolDefinition) -> (String, String) {
    let description = definition.description().trim();
    let first = description
        .split_once(". ")
        .map_or(description, |(sentence, _)| sentence)
        .trim_end_matches('.');
    (
        crate::code_mode_description::normalize_identifier(definition.name()),
        format!("{first}. Arguments: {{ {} }}.", arguments(definition)),
    )
}

fn arguments(definition: &ToolDefinition) -> String {
    let schema = definition.parameters().map(|schema| schema.as_value());
    let required = schema
        .and_then(|schema| schema.get("required"))
        .and_then(serde_json::Value::as_array);
    schema
        .and_then(|schema| schema.get("properties"))
        .and_then(serde_json::Value::as_object)
        .map(|properties| {
            properties
                .keys()
                .map(|name| {
                    let needed = required.is_some_and(|required| {
                        required.iter().any(|value| value.as_str() == Some(name))
                    });
                    if needed {
                        name.clone()
                    } else {
                        format!("{name}?")
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default()
}
