use super::registry::Catalog;
use super::*;
use crate::embedded::{CodeModeHost, CodeModeHostError};
use nanocode_code_mode::remote::{CodeModeExecutors, Placement};
use nanocode_sync::{Atom, watch};

use crate::effects::{Deferred, ended};

pub struct ToolRuntime {
    inner: Runtime,
    execution_denied: bool,
    cell_preempted: watch::Sender<bool>,
    python_policy: Result<(), &'static str>,
    recovery: Option<Arc<dyn crate::ToolRecovery>>,
    before_tool: Option<crate::BeforeTool>,
    effect_gate: Option<Arc<dyn crate::effects::EffectGate>>,
    tool_settings: nanocode_tool_contracts::ToolSettings,
    web_search: bool,
}

enum Runtime {
    Native(NativeToolRuntime),
    Host(crate::embedded::EmbeddedToolRuntime),
}

#[derive(Clone)]
pub struct ToolRuntimeControl {
    inner: RuntimeControl,
    cell_preempted: watch::Sender<bool>,
}

#[derive(Clone)]
enum RuntimeControl {
    Native(NativeToolRuntimeControl),
    Host(crate::embedded::EmbeddedToolRuntimeControl),
}

impl ToolRuntime {
    pub(crate) fn providers(&self) -> &[Arc<dyn DynamicToolProvider>] {
        match &self.inner {
            Runtime::Native(runtime) => &runtime.registry.providers,
            Runtime::Host(runtime) => &runtime.providers,
        }
    }

    pub fn current_host_binding(&self, session_id: &str) -> Option<crate::StagedToolDescription> {
        self.providers()
            .iter()
            .find_map(|provider| provider.current_host_binding(session_id))
    }

    pub fn render_specs(
        &self,
        session_id: &str,
        mcp_description_override: Option<&str>,
    ) -> Result<Vec<ToolDefinition>, String> {
        match &self.inner {
            Runtime::Native(runtime) => Ok(runtime.specs_for(
                runtime.known_catalog(session_id).as_deref(),
                mcp_description_override,
            )),
            Runtime::Host(runtime) => runtime
                .render_contract(session_id, mcp_description_override)
                .map(|(specs, _)| specs),
        }
    }

    pub(crate) fn install_specs(
        &self,
        session_id: &str,
        mcp_description_override: Option<&str>,
    ) -> Result<Vec<ToolDefinition>, String> {
        match &self.inner {
            Runtime::Native(runtime) => {
                let hand = if crate::sim::mutated(crate::sim::Mutation::InstallWithoutHandFacts) {
                    runtime.known_catalog(session_id)
                } else {
                    runtime
                        .hand_catalog(session_id)
                        .map_err(|error| error.to_string())?
                };
                let binding = runtime.binding(session_id);
                Ok(runtime.specs_for(
                    hand.as_deref(),
                    mcp_description_override
                        .or(binding.as_ref().map(|binding| binding.lines.as_str())),
                ))
            }
            Runtime::Host(runtime) => runtime.install_specs(session_id, mcp_description_override),
        }
    }

    #[must_use]
    pub fn hand_changed(&self) -> bool {
        match &self.inner {
            Runtime::Native(runtime) => runtime.hand_changed(),
            Runtime::Host(_) => false,
        }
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

    async fn barrier(&self) -> Result<(), CodeModeHostError> {
        self.python_policy.map_err(CodeModeHostError::unsent)?;
        let Some(gate) = &self.effect_gate else {
            return Ok(());
        };
        if let Runtime::Host(runtime) = &self.inner
            && runtime.carries_barrier()
        {
            return Ok(());
        }
        gate.settle().await.map_err(|issue| {
            CodeModeHostError::unsent(format!(
                "the turn log was not saved: {issue}; the cell was not started"
            ))
        })
    }

    pub fn new(
        workspace: impl Into<PathBuf>,
        builtin_tools: Vec<Arc<dyn Tool>>,
        context: Arc<nanocode_home::SessionContext>,
    ) -> Self {
        Self {
            inner: Runtime::Native(NativeToolRuntime::new(workspace, builtin_tools, context)),
            execution_denied: false,
            cell_preempted: watch::Sender::default(),
            python_policy: Ok(()),
            recovery: None,
            before_tool: None,
            effect_gate: None,
            tool_settings: nanocode_tool_contracts::ToolSettings::DEFAULT,
            web_search: false,
        }
    }

    #[must_use]
    pub const fn web_search_enabled(&self) -> bool {
        self.web_search
    }

    #[must_use]
    pub fn new_with_tools(
        workspace: impl Into<PathBuf>,
        builtin_tools: Vec<Arc<dyn Tool>>,
        tools: &Tools,
        context: Arc<nanocode_home::SessionContext>,
    ) -> Self {
        let (scoped, python_only) = tools.scoped(&context);
        let tools = scoped.as_ref();
        let inner = if tools.embedded_host.is_some() {
            Runtime::Host(
                crate::embedded::EmbeddedToolRuntime::new(workspace, builtin_tools)
                    .with_tools(tools, python_only, Some(context))
                    .without_before_tool(),
            )
        } else {
            Runtime::Native(NativeToolRuntime::new_with_tools(
                workspace,
                builtin_tools,
                tools,
                context,
            ))
        };
        Self {
            inner,
            execution_denied: false,
            cell_preempted: watch::Sender::default(),
            python_policy: tools.python_policy(),
            recovery: tools.recovery(),
            before_tool: tools.before_tool(),
            effect_gate: tools.effect_gate(),
            tool_settings: tools.tool_settings(),
            web_search: tools.web_search_enabled(),
        }
    }

    async fn admit_cell(
        &self,
        source: &str,
    ) -> Result<Option<CodeModeExecution>, CodeModeHostError> {
        if let Some(stopped) =
            crate::wait_before_code(source, self.before_tool.as_ref(), &self.cell_preempted).await
        {
            return Ok(Some(stopped));
        }
        self.barrier().await?;
        Ok((*self.cell_preempted.borrow())
            .then(|| CodeModeExecution::interrupted_before_start(0.0)))
    }

    fn deferred(&self, context: ToolContext<'_>, source: &str) -> Option<Arc<Deferred>> {
        Deferred::new(self.effect_gate.as_ref(), context, source)
    }

    const fn stamp<'call>(&self, context: ToolContext<'call>) -> ToolContext<'call> {
        if self.tool_settings.is_default() {
            context
        } else {
            context.with_tool_settings(self.tool_settings)
        }
    }

    const fn stamp_owned(&self, context: OwnedToolContext) -> OwnedToolContext {
        if self.tool_settings.is_default() {
            context
        } else {
            context.with_tool_settings(self.tool_settings)
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn holds_nested_metadata(&self) -> bool {
        match &self.inner {
            Runtime::Native(runtime) => runtime.holds_nested_metadata(),
            Runtime::Host(_) => false,
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn nested_tool_metadata(&self) -> Arc<[Arc<Value>]> {
        match &self.inner {
            Runtime::Native(runtime) => runtime.nested_tool_metadata(),
            Runtime::Host(_) => Arc::from([]),
        }
    }

    #[must_use]
    pub fn control(&self) -> ToolRuntimeControl {
        ToolRuntimeControl {
            cell_preempted: self.cell_preempted.clone(),
            inner: match &self.inner {
                Runtime::Native(runtime) => RuntimeControl::Native(runtime.control()),
                Runtime::Host(runtime) => RuntimeControl::Host(runtime.control()),
            },
        }
    }

    pub fn default_shell_name(&self) -> &str {
        match &self.inner {
            Runtime::Native(runtime) => runtime.default_shell_name(),
            Runtime::Host(runtime) => runtime.default_shell_name(),
        }
    }

    pub fn working_directory(&self) -> &str {
        match &self.inner {
            Runtime::Native(runtime) => runtime.working_directory(),
            Runtime::Host(runtime) => runtime.working_directory(),
        }
    }

    #[must_use]
    pub fn context_shell(&self) -> Arc<str> {
        match &self.inner {
            Runtime::Native(runtime) => runtime.context_shell(),
            Runtime::Host(runtime) => runtime.context_shell(),
        }
    }

    #[must_use]
    pub fn context_directory(&self) -> Arc<str> {
        match &self.inner {
            Runtime::Native(runtime) => runtime.context_directory(),
            Runtime::Host(runtime) => runtime.context_directory(),
        }
    }

    pub fn is_code_only(&self) -> bool {
        match &self.inner {
            Runtime::Native(runtime) => runtime.is_code_only(),
            Runtime::Host(runtime) => runtime.is_code_only(),
        }
    }

    #[must_use]
    pub fn running_tasks(&self) -> Vec<crate::contract::RunningTask> {
        match &self.inner {
            Runtime::Native(runtime) => runtime
                .workspace
                .iter()
                .flat_map(|workspace| workspace.tools())
                .flat_map(|tool| tool.running_tasks())
                .collect(),
            Runtime::Host(_) => Vec::new(),
        }
    }

    pub fn model_specs(&self, session_id: &str) -> Vec<ToolDefinition> {
        match &self.inner {
            Runtime::Native(runtime) => runtime.model_specs(session_id),
            Runtime::Host(runtime) => runtime.model_specs(session_id),
        }
    }

    pub fn try_model_specs(&self, session_id: &str) -> Result<Vec<ToolDefinition>, String> {
        match &self.inner {
            Runtime::Native(runtime) => Ok(runtime.model_specs(session_id)),
            Runtime::Host(runtime) => runtime.try_model_specs(session_id),
        }
    }

    pub(crate) fn model_contract(
        &self,
        session_id: &str,
    ) -> (Vec<ToolDefinition>, Vec<(String, String)>) {
        match &self.inner {
            Runtime::Native(runtime) => runtime.model_contract(session_id),
            Runtime::Host(runtime) => runtime.model_contract(session_id),
        }
    }

    pub(crate) fn try_model_contract(
        &self,
        session_id: &str,
    ) -> Result<crate::ModelContract, String> {
        match &self.inner {
            Runtime::Native(runtime) => Ok(runtime.model_contract(session_id)),
            Runtime::Host(runtime) => runtime.try_model_contract(session_id),
        }
    }

    #[doc(hidden)]
    pub fn registered_code_mode_definitions(&self) -> Vec<ToolDefinition> {
        match &self.inner {
            Runtime::Native(runtime) => runtime.registry.registered_code_mode_definitions(),
            Runtime::Host(runtime) => runtime.registered_code_mode_definitions(),
        }
    }

    pub fn supports_parallel_tool_calls(&self, name: &str) -> bool {
        match &self.inner {
            Runtime::Native(runtime) => runtime.supports_parallel_tool_calls(name),
            Runtime::Host(runtime) => runtime.supports_parallel_tool_calls(name),
        }
    }

    pub fn contains(&self, name: &str) -> bool {
        match &self.inner {
            Runtime::Native(runtime) => runtime.contains(name),
            Runtime::Host(runtime) => runtime.contains(name),
        }
    }

    #[must_use]
    pub fn can_call_direct(&self, name: &str) -> bool {
        match &self.inner {
            Runtime::Native(runtime) => {
                let exposure = runtime.exposure.unwrap_or_default();
                if name == code_mode::PYTHON_TOOL_NAME {
                    exposure.is_available_in_code_mode()
                } else {
                    runtime.registry.can_call_direct(name, exposure)
                }
            }
            Runtime::Host(runtime) => runtime.can_call_direct(name),
        }
    }

    #[must_use]
    pub const fn with_execution_denied(mut self, denied: bool) -> Self {
        self.execution_denied = denied;
        self
    }

    #[must_use]
    pub fn is_execution_denied(&self, session_id: &str) -> bool {
        self.execution_denied
            || match &self.inner {
                Runtime::Native(runtime) => runtime
                    .executors
                    .as_ref()
                    .is_some_and(|executors| executors.is_execution_denied(session_id)),
                Runtime::Host(_) => false,
            }
    }

    fn execution_refusal(&self, context: ToolContext<'_>) -> Option<CodeModeHostError> {
        self.is_execution_denied(context.session_id())
            .then(|| CodeModeHostError::unsent(Self::EXECUTION_DISABLED))
    }

    pub fn execute_code<'call>(
        &'call self,
        source: &'call str,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        if let Some(error) = self.execution_refusal(context) {
            return Box::pin(async move { Ok(CodeModeExecutors::failed(&error)) });
        }
        let context = self.stamp(context);
        Box::pin(async move {
            if let Some(interrupted) = self.admit_cell(source).await? {
                return Ok(interrupted);
            }
            let deferred = self.deferred(context, source);
            let hook = deferred.as_ref().map(Deferred::hook);
            let context = context.with_cell_gate(hook.as_ref());
            let execution = match &self.inner {
                Runtime::Native(runtime) => runtime.execute_code(source, context).await,
                Runtime::Host(runtime) => runtime.execute_code(source, context).await,
            };
            ended(deferred.as_deref(), &execution).await;
            execution
        })
    }

    pub fn execute_code_with_updates<'call>(
        &'call self,
        source: &'call str,
        context: ToolContext<'call>,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        if let Some(error) = self.execution_refusal(context) {
            return Box::pin(async move { Ok(CodeModeExecutors::failed(&error)) });
        }
        let context = self.stamp(context);
        Box::pin(async move {
            if let Some(interrupted) = self.admit_cell(source).await? {
                return Ok(interrupted);
            }
            let deferred = self.deferred(context, source);
            let hook = deferred.as_ref().map(Deferred::hook);
            let context = context.with_cell_gate(hook.as_ref());
            let execution = match &self.inner {
                Runtime::Native(runtime) => {
                    runtime
                        .execute_code_with_updates(source, context, observer)
                        .await
                }
                Runtime::Host(runtime) => {
                    runtime
                        .execute_code_with_updates(source, context, observer)
                        .await
                }
            };
            ended(deferred.as_deref(), &execution).await;
            execution
        })
    }

    pub fn execute_code_owned<'call>(
        &'call self,
        source: &'call str,
        context: OwnedToolContext,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        if let Some(error) = self.execution_refusal(context.as_context()) {
            return Box::pin(async move { Ok(CodeModeExecutors::failed(&error)) });
        }
        let context = self.stamp_owned(context);
        Box::pin(async move {
            if let Some(interrupted) = self.admit_cell(source).await? {
                return Ok(interrupted);
            }
            let deferred = self.deferred(context.as_context(), source);
            let context = context.with_cell_gate(deferred.as_ref().map(Deferred::hook));
            let execution = match &self.inner {
                Runtime::Native(runtime) => runtime.execute_code_owned(source, context).await,
                Runtime::Host(runtime) => runtime.execute_code_owned(source, context).await,
            };
            ended(deferred.as_deref(), &execution).await;
            execution
        })
    }

    pub fn execute_code_owned_with_updates<'call>(
        &'call self,
        source: &'call str,
        context: OwnedToolContext,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        if let Some(error) = self.execution_refusal(context.as_context()) {
            return Box::pin(async move { Ok(CodeModeExecutors::failed(&error)) });
        }
        let context = self.stamp_owned(context);
        Box::pin(async move {
            if let Some(interrupted) = self.admit_cell(source).await? {
                return Ok(interrupted);
            }
            let deferred = self.deferred(context.as_context(), source);
            let context = context.with_cell_gate(deferred.as_ref().map(Deferred::hook));
            let execution = match &self.inner {
                Runtime::Native(runtime) => {
                    runtime
                        .execute_code_owned_with_updates(source, context, observer)
                        .await
                }
                Runtime::Host(runtime) => {
                    runtime
                        .execute_code_owned_with_updates(source, context, observer)
                        .await
                }
            };
            ended(deferred.as_deref(), &execution).await;
            execution
        })
    }

    pub fn wait_for_code<'call>(
        &'call self,
        input: &'call str,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        if let Some(error) = self.execution_refusal(context) {
            return Box::pin(async move { Ok(CodeModeExecutors::failed(&error)) });
        }
        let context = self.stamp(context);
        Box::pin(async move {
            self.barrier().await?;
            match &self.inner {
                Runtime::Native(runtime) => runtime.wait_for_code(input, context).await,
                Runtime::Host(runtime) => runtime.wait_for_code(input, context).await,
            }
        })
    }

    pub fn wait_for_code_with_updates<'call>(
        &'call self,
        input: &'call str,
        context: ToolContext<'call>,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        if let Some(error) = self.execution_refusal(context) {
            return Box::pin(async move { Ok(CodeModeExecutors::failed(&error)) });
        }
        let context = self.stamp(context);
        Box::pin(async move {
            self.barrier().await?;
            match &self.inner {
                Runtime::Native(runtime) => {
                    runtime
                        .wait_for_code_with_updates(input, context, observer)
                        .await
                }
                Runtime::Host(runtime) => {
                    runtime
                        .wait_for_code_with_updates(input, context, observer)
                        .await
                }
            }
        })
    }

    pub fn recover_code<'call>(
        &'call self,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<Option<CodeModeExecution>, crate::embedded::CodeModeHostError>,
    > {
        if let Some(error) = self.execution_refusal(context) {
            return Box::pin(async move { Ok(Some(CodeModeExecutors::failed(&error))) });
        }
        let context = self.stamp(context);
        Box::pin(async move {
            match &self.inner {
                Runtime::Native(runtime) => runtime.recover_code(context).await,
                Runtime::Host(runtime) => runtime.recover_code(context).await,
            }
        })
    }

    pub fn recover_tool<'call>(
        &'call self,
        name: &'call str,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<'call, Option<ToolOutput>> {
        if let Some(error) = self.execution_refusal(context) {
            return Box::pin(async move { Some(ToolOutput::error(error.message())) });
        }
        let context = self.stamp(context);
        Box::pin(async move {
            match &self.inner {
                Runtime::Native(_) => self.recovery.as_ref()?.recover(name, context).await,
                Runtime::Host(runtime) => runtime.recover_tool(name, context).await,
            }
        })
    }

    pub fn execute_tool<'call>(
        &'call self,
        name: &'call str,
        input: ToolInput,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<ToolOutput, crate::embedded::CodeModeHostError>,
    > {
        if let Some(error) = self.execution_refusal(context) {
            return Box::pin(async move { Ok(ToolOutput::error(error.message())) });
        }
        let context = self.stamp(context);
        Box::pin(async move {
            if let Err(output) = crate::wait_before_tool(self.before_tool.as_ref()).await {
                return Ok(output);
            }
            match &self.inner {
                Runtime::Native(runtime) => {
                    if !self.can_call_direct(name) {
                        return Ok(ToolOutput::error(format!(
                            "unsupported direct tool call: {name}"
                        )));
                    }
                    if let Some(refusal) = runtime.undispatched(name, context.session_id()) {
                        return Ok(refusal);
                    }
                    crate::effects::gated(
                        self.effect_gate.as_ref(),
                        name,
                        input,
                        context,
                        |input, context| runtime.execute_tool(name, input, context),
                    )
                    .await
                }
                Runtime::Host(runtime) => runtime.execute_tool(name, input, context).await,
            }
        })
    }

    #[doc(hidden)]
    pub fn execute_nested_tool<'call>(
        &'call self,
        name: &'call str,
        input: Value,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<'call, ToolOutput> {
        if let Some(error) = self.execution_refusal(context) {
            return Box::pin(async move { ToolOutput::error(error.message()) });
        }
        let context = self.stamp(context);
        match &self.inner {
            Runtime::Native(runtime) => runtime.execute_nested_tool(name, input, context),
            Runtime::Host(_) => Box::pin(async move {
                ToolOutput::error(format!(
                    "`{name}` cannot run here for another hand because this runtime delegates Code Mode to its own host"
                ))
            }),
        }
    }

    #[must_use]
    pub fn session_notices(&self, session_id: &str) -> Vec<String> {
        match &self.inner {
            Runtime::Native(runtime) => {
                nanocode_code_mode::CodeModeToolset::session_notices(&*runtime.registry, session_id)
            }
            Runtime::Host(_) => Vec::new(),
        }
    }

    pub async fn session_notice(&self, session_id: &str) {
        match &self.inner {
            Runtime::Native(runtime) => {
                nanocode_code_mode::CodeModeToolset::session_notice(&*runtime.registry, session_id)
                    .await;
            }
            Runtime::Host(_) => std::future::pending().await,
        }
    }

    #[must_use]
    pub fn session_busy(&self, session_id: &str) -> bool {
        match &self.inner {
            Runtime::Native(runtime) => {
                nanocode_code_mode::CodeModeToolset::session_busy(&*runtime.registry, session_id)
            }
            Runtime::Host(_) => false,
        }
    }

    pub async fn close_session(&self, session_id: &str) {
        match &self.inner {
            Runtime::Native(runtime) => {
                for policy in &runtime.registry.policies {
                    policy.close_session(session_id).await;
                }
            }
            Runtime::Host(runtime) => runtime.close_session(session_id).await,
        }
    }

    pub async fn hand_notices(
        &self,
        session_id: &str,
        wait: std::time::Duration,
    ) -> Result<crate::embedded::JobNotices, crate::embedded::CodeModeHostError> {
        match &self.inner {
            Runtime::Native(runtime) => match &runtime.executors {
                Some(executors) => {
                    nanocode_code_mode::embedded::CodeModeHost::notices(executors, session_id, wait)
                        .await
                }
                None => Ok(crate::embedded::JobNotices::default()),
            },
            Runtime::Host(runtime) => runtime.hand_notices(session_id, wait).await,
        }
    }
}

impl ToolRuntimeControl {
    #[must_use]
    pub fn cells_retired(&self) -> bool {
        match &self.inner {
            RuntimeControl::Native(control) => control.code_mode.retired(),
            RuntimeControl::Host(control) => control.quiet(),
        }
    }

    #[must_use]
    pub fn quiet(&self) -> bool {
        match &self.inner {
            RuntimeControl::Native(control) => control.quiet(),
            RuntimeControl::Host(control) => control.quiet(),
        }
    }

    pub fn settle_preempt(&self) {
        if !crate::sim::mutated(crate::sim::Mutation::PreemptLatchKept) {
            self.cell_preempted.send_replace(false);
        }
        match &self.inner {
            RuntimeControl::Native(control) => control.settle_preempt(),
            RuntimeControl::Host(control) => control.settle_preempt(),
        }
    }

    pub fn preempt_turn<'call>(&'call self) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            self.cell_preempted.send_replace(true);
            match &self.inner {
                RuntimeControl::Native(control) => control.preempt_turn().await,
                RuntimeControl::Host(control) => control.preempt_turn().await,
            }
        })
    }

    pub fn begin_turn(&self) {
        if !crate::sim::mutated(crate::sim::Mutation::BeginTurnKeepsPreempt) {
            self.cell_preempted.send_replace(false);
        }
        match &self.inner {
            RuntimeControl::Native(control) => control.begin_turn(),
            RuntimeControl::Host(control) => control.begin_turn(),
        }
    }

    pub fn detach_turn_with_updates<'call>(
        &'call self,
        observer: &'call mut (dyn FnMut(&str) -> Box<dyn CodeModeObserver> + Send),
    ) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            match &self.inner {
                RuntimeControl::Native(control) => control.detach_turn_with_updates(observer).await,
                RuntimeControl::Host(control) => control.detach_turn_with_updates(observer).await,
            }
        })
    }

    pub fn cancel_turn<'call>(&'call self) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            match &self.inner {
                RuntimeControl::Native(control) => control.cancel_turn().await,
                RuntimeControl::Host(control) => control.cancel_turn().await,
            }
        })
    }

    pub fn cancel_turn_with_updates<'call>(
        &'call self,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            match &self.inner {
                RuntimeControl::Native(control) => control.cancel_turn_with_updates(observer).await,
                RuntimeControl::Host(control) => control.cancel_turn_with_updates(observer).await,
            }
        })
    }

    pub async fn release_local(&self) {
        if let RuntimeControl::Native(control) = &self.inner {
            control.release_local().await;
        }
    }

    pub fn cancel<'call>(&'call self) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            match &self.inner {
                RuntimeControl::Native(control) => control.cancel().await,
                RuntimeControl::Host(control) => control.cancel().await,
            }
        })
    }

    pub fn cancel_with_updates<'call>(
        &'call self,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            match &self.inner {
                RuntimeControl::Native(control) => control.cancel_with_updates(observer).await,
                RuntimeControl::Host(control) => control.cancel_with_updates(observer).await,
            }
        })
    }
}

struct NativeToolRuntime {
    context: Arc<nanocode_home::SessionContext>,
    brain_web: bool,
    python_environment_note: Option<Arc<str>>,
    pub(super) registry: Arc<ToolRegistry>,
    exposure: Option<ToolExposure>,
    prefer_direct: bool,
    deferred_tools_guidance_enabled: bool,
    code_mode: code_mode::CodeModeRuntime,
    workspace: Option<Arc<dyn crate::workspace_runtime::WorkspaceExecutor>>,
    current_turn: Arc<AtomicU64>,
    default_shell_name: Arc<str>,
    working_directory: Arc<str>,
    executors: Option<CodeModeExecutors>,
    opened_on: Option<u64>,
    sessions: Arc<Atom<HashSet<Arc<str>>>>,
    text_pins: Option<Arc<dyn crate::TextPins>>,
    layout: crate::code_mode_description::ExecLayout,
    cell_yield: Option<std::time::Duration>,
    output_budget: Option<usize>,
}

#[doc(hidden)]
#[derive(Clone)]
struct NativeToolRuntimeControl {
    code_mode: code_mode::CodeModeControl,
    workspace: Option<Arc<dyn crate::workspace_runtime::WorkspaceExecutor>>,
    current_turn: Arc<AtomicU64>,
    executors: Option<CodeModeExecutors>,
    sessions: Arc<Atom<HashSet<Arc<str>>>>,
    metadata: Arc<super::registry::HeldMetadata>,
}

struct IgnoreUpdates;

impl CodeModeObserver for IgnoreUpdates {
    fn update(&mut self, _update: crate::embedded::CodeModeUpdate<'_>) {}
}

#[derive(Default)]
struct HandTools {
    definitions: Vec<ToolDefinition>,
    callbacks: Vec<Arc<dyn Tool>>,
}

impl NativeToolRuntime {
    pub fn new(
        workspace: impl Into<PathBuf>,
        builtin_tools: Vec<Arc<dyn Tool>>,
        context: Arc<nanocode_home::SessionContext>,
    ) -> Self {
        Self::new_inner(workspace.into(), builtin_tools, None, &[], context)
    }

    pub fn new_with_tools(
        workspace: impl Into<PathBuf>,
        builtin_tools: Vec<Arc<dyn Tool>>,
        tools: &Tools,
        context: Arc<nanocode_home::SessionContext>,
    ) -> Self {
        let source = tools
            .workspace_source()
            .filter(|_| tools.workspace_enabled());
        let root = source.map_or_else(|| workspace.into(), |source| source.root().to_owned());
        let executor =
            source.map(|source| source.create(tools.process_environment().as_ref().clone(), None));
        let policies = tools.code_mode_policies();
        Self::new_inner(root, builtin_tools, executor, &policies, context).with_tools(tools)
    }

    fn new_inner(
        workspace: PathBuf,
        builtin_tools: Vec<Arc<dyn Tool>>,
        executor: Option<Arc<dyn crate::workspace_runtime::WorkspaceExecutor>>,
        policies: &[Arc<dyn crate::CodeModeToolPolicy>],
        context: Arc<nanocode_home::SessionContext>,
    ) -> Self {
        let current_turn = Arc::new(AtomicU64::new(0));
        let default_shell_name = Arc::from(nanocode_home::shell::default_shell_name());
        let working_directory = Arc::from(workspace.to_string_lossy().into_owned());
        let brain_web = context.settings.python_only == Some(true);
        let mut handlers = executor.as_ref().map_or_else(Vec::new, |workspace| {
            workspace
                .tools()
                .into_iter()
                .filter(|tool| {
                    let definition = tool.definition();
                    let name = definition.name();
                    !policies.iter().any(|policy| policy.hidden_host_tool(name))
                })
                .collect()
        });
        handlers.extend(builtin_tools);
        if !context.settings.hidden_tools.is_empty() {
            handlers.retain(|tool| !context.settings.is_tool_hidden(tool.definition().name()));
        }
        let python_environment_note = context.settings.python_environment_note().map(Arc::from);
        let code_mode = code_mode::CodeModeRuntime::new_with_turn(
            Arc::clone(&current_turn),
            Arc::clone(&context),
        );
        #[cfg(not(target_family = "wasm"))]
        code_mode.set_working_directory(workspace);
        Self {
            context,
            brain_web,
            python_environment_note,
            registry: Arc::new(ToolRegistry::from_ordered(handlers)),
            exposure: None,
            prefer_direct: false,
            deferred_tools_guidance_enabled: false,
            code_mode,
            workspace: executor,
            current_turn,
            default_shell_name,
            working_directory,
            executors: None,
            opened_on: None,
            sessions: Arc::default(),
            text_pins: None,
            layout: crate::code_mode_description::ExecLayout::default(),
            cell_yield: None,
            output_budget: None,
        }
    }

    fn with_tools(mut self, tools: &Tools) -> Self {
        if tools
            .code_mode_executors
            .as_ref()
            .and_then(CodeModeExecutors::required_executor)
            .is_none()
        {
            tools.start_providers();
        }
        self.text_pins.clone_from(&tools.text_pins);
        self.prefer_direct |= tools.prefers_direct();
        self.layout.clone_from(&tools.code_tools_layout);
        let registry = Arc::make_mut(&mut self.registry);
        registry.exclude_code_tools(&tools.excluded_code_tools);
        for policy in tools.code_mode_policies() {
            if !registry
                .policies
                .iter()
                .any(|existing| Arc::ptr_eq(existing, &policy))
            {
                registry.add_policy(policy);
            }
        }
        if self.exposure.is_none() {
            let exposure = tools.exposure();
            self.exposure = Some(exposure);
            registry.set_all_exposures(exposure);
        }
        self.deferred_tools_guidance_enabled |= tools.deferred_tools_guidance_enabled;
        registry.extend(tools.registered.iter().map(|tool| {
            (
                Arc::clone(&tool.handler),
                tool.exposure.unwrap_or_else(|| tools.exposure()),
            )
        }));
        registry.extend(
            tools
                .provider_direct
                .iter()
                .cloned()
                .map(|tool| (tool, tools.exposure())),
        );
        registry.extend(
            tools
                .provider_code
                .iter()
                .cloned()
                .map(|tool| (tool, ToolExposure::CodeModeOnly)),
        );
        registry.providers.extend(tools.providers.iter().cloned());
        self.executors =
            tools
                .code_mode_executors
                .as_ref()
                .map(|executors| match tools.session() {
                    Some(session) => executors.for_session(
                        session.session_id(),
                        session.root_session_id(),
                        tools.backend(),
                    ),
                    None => executors.clone(),
                });
        self.opened_on = self
            .executors
            .as_ref()
            .and_then(CodeModeExecutors::hand_revision);
        let pool = tools.runner_pool.clone().map(|pool| match &self.executors {
            Some(executors) => pool.with_code_mode_executors(executors.clone()),
            None => pool,
        });
        registry.route_workspaces(
            &tools.remote_runners,
            tools.process_route_store.clone(),
            pool.as_ref(),
        );
        if let Some(holds) = tools.holds() {
            registry.hold(&holds);
        }
        if tools.without_escalation {
            registry.without_escalation();
        }
        if let Some(working_directory) = &tools.working_directory {
            self.working_directory = Arc::clone(working_directory);
            #[cfg(not(target_family = "wasm"))]
            self.code_mode
                .set_working_directory(PathBuf::from(working_directory.as_ref()));
        }
        #[cfg(not(target_family = "wasm"))]
        self.code_mode
            .set_process_environment(tools.process_environment());
        if let Some(default_shell) = &tools.default_shell {
            self.default_shell_name = Arc::clone(default_shell);
        }
        self.cell_yield = tools.cell_yield;
        self.output_budget = tools.output_budget();
        registry.apply_exposure_overrides(&tools.direct_code_tools);
        registry.hand_calls = tools
            .hand_calls
            .clone()
            .or_else(|| self.executors.as_ref().map(CodeModeExecutors::calls));
        registry.hand_authorizer = tools.hand_authorizer.clone();
        self
    }

    fn track(&self, session_id: &str) {
        if !self.sessions.read(|sessions| sessions.contains(session_id)) {
            if let Some(executors) = &self.executors {
                executors.bind_brain_web(session_id, self.brain_web);
            }
            self.sessions.update(|sessions| {
                if !sessions.contains(session_id) {
                    sessions.insert(Arc::from(session_id));
                }
            });
        }
    }

    fn placement(&self, session_id: &str) -> Placement {
        let Some(executors) = &self.executors else {
            return Placement::Local;
        };
        self.track(session_id);
        executors.placement(session_id)
    }

    async fn ready_placement(&self, session_id: &str) -> Placement {
        let Some(executors) = &self.executors else {
            return Placement::Local;
        };
        self.track(session_id);
        executors.ready_placement(session_id).await
    }

    fn record(&self, session_id: &str, executor: Option<&Arc<str>>, execution: &CodeModeExecution) {
        if let Some(executors) = &self.executors {
            executors.record(session_id, executor, execution);
        }
    }

    fn hand_tools(&self, session_id: &str) -> Result<HandTools, CodeModeHostError> {
        let Some(executors) = &self.executors else {
            return Ok(HandTools::default());
        };
        let definitions = executors.tool_definitions(session_id)?;
        let callbacks = if executors.supports_local_tools(session_id) {
            let names = definitions
                .iter()
                .map(|tool| tool.name().to_owned())
                .collect();
            let mut callbacks = self.registry.callback_tools(&names);
            if !executors.forwards_mcp(session_id) {
                callbacks
                    .retain(|tool| tool.definition().name() != nanocode_tools::MCP_DISPATCH_TOOL);
            }
            if executors.required_executor().is_some() {
                callbacks.retain(|tool| tool.brain_owned());
            }
            callbacks
        } else {
            Vec::new()
        };
        Ok(HandTools {
            definitions,
            callbacks,
        })
    }

    fn known_catalog(&self, session_id: &str) -> Option<Arc<Catalog>> {
        self.hand_catalog(session_id).unwrap_or_else(|error| {
            nanocode_trace::warn!(%error, "hand tool discovery failed");
            Some(self.registry.hand_catalog(Vec::new()))
        })
    }

    fn hand_catalog(&self, session_id: &str) -> Result<Option<Arc<Catalog>>, CodeModeHostError> {
        let Placement::Hand(_) = self.placement(session_id) else {
            return Ok(None);
        };
        if !self
            .exposure
            .unwrap_or_default()
            .is_available_in_code_mode()
        {
            return Ok(None);
        }
        let HandTools {
            mut definitions,
            callbacks,
        } = self.hand_tools(session_id)?;
        definitions.retain(|tool| {
            !self.context.settings.is_tool_hidden(tool.name())
                && !self
                    .registry
                    .policies
                    .iter()
                    .any(|policy| policy.hidden_host_tool(tool.name()))
        });
        definitions.extend(callbacks.iter().map(|tool| tool.definition()));
        Ok(Some(self.registry.hand_catalog(definitions)))
    }

    fn undispatched(&self, name: &str, session_id: &str) -> Option<ToolOutput> {
        let executors = self
            .executors
            .as_ref()
            .filter(|_| !self.registry.brain_owned(name))?;
        let hand = executors.required_executor()?;
        let lost = executors.reachable(session_id, &hand).err()?;
        Some(ToolOutput::error(lost.to_string()))
    }

    fn hand_changed(&self) -> bool {
        self.executors
            .as_ref()
            .is_some_and(|executors| executors.hand_revision() != self.opened_on)
    }

    fn context_shell(&self) -> Arc<str> {
        self.executors
            .as_ref()
            .and_then(CodeModeExecutors::required_shell)
            .map_or_else(|| Arc::clone(&self.default_shell_name), Arc::from)
    }

    fn context_directory(&self) -> Arc<str> {
        self.executors
            .as_ref()
            .and_then(CodeModeExecutors::required_workspace)
            .map_or_else(
                || Arc::clone(&self.working_directory),
                |(directory, _)| Arc::from(directory),
            )
    }

    async fn execute_routed(
        &self,
        source: &str,
        context: OwnedToolContext,
        observer: Option<&mut dyn CodeModeObserver>,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        if let (Some(executors), Placement::Hand(hand)) = (
            &self.executors,
            self.ready_placement(&context.session_id).await,
        ) {
            let tools = self
                .hand_tools(&context.session_id)
                .map(|tools| tools.callbacks)
                .unwrap_or_default();
            return Ok(executors
                .execute_on(hand, tools, source, context.as_context(), observer)
                .await);
        }
        let session_id = self.executors.is_some().then(|| context.session_id.clone());
        let execution = match observer {
            Some(observer) => {
                self.code_mode
                    .execute_with_updates(source, self.registry.clone(), context, observer)
                    .await
            }
            None => {
                self.code_mode
                    .execute(source, self.registry.clone(), context)
                    .await
            }
        };
        if let Some(session_id) = session_id {
            self.record(&session_id, None, &execution);
        }
        Ok(execution)
    }

    #[must_use]
    pub fn default_shell_name(&self) -> &str {
        &self.default_shell_name
    }

    #[must_use]
    pub fn working_directory(&self) -> &str {
        &self.working_directory
    }

    #[doc(hidden)]
    #[must_use]
    pub fn control(&self) -> NativeToolRuntimeControl {
        NativeToolRuntimeControl {
            code_mode: self.code_mode.control(),
            workspace: self.workspace.clone(),
            current_turn: Arc::clone(&self.current_turn),
            executors: self.executors.clone(),
            sessions: Arc::clone(&self.sessions),
            metadata: self.registry.held_metadata(),
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn holds_nested_metadata(&self) -> bool {
        self.registry.holds_nested_metadata()
    }

    #[doc(hidden)]
    #[must_use]
    pub fn nested_tool_metadata(&self) -> Arc<[Arc<Value>]> {
        self.registry.shared_nested_tool_metadata()
    }

    #[must_use]
    pub fn is_code_only(&self) -> bool {
        !self.prefer_direct && self.exposure.unwrap_or_default() == ToolExposure::CodeModeOnly
    }

    #[must_use]
    pub fn model_specs(&self, session_id: &str) -> Vec<ToolDefinition> {
        self.specs_for(
            self.known_catalog(session_id).as_deref(),
            self.binding(session_id).as_ref().map(|v| v.lines.as_str()),
        )
    }

    fn binding(&self, session_id: &str) -> Option<crate::StagedToolDescription> {
        self.registry
            .providers
            .iter()
            .find_map(|p| p.current_host_binding(session_id))
    }

    fn specs_for(
        &self,
        hand: Option<&Catalog>,
        mcp_description_override: Option<&str>,
    ) -> Vec<ToolDefinition> {
        let (catalog, provider_summaries) = match hand {
            Some(catalog) => (catalog, Vec::new()),
            None => (
                self.registry.catalog().as_ref(),
                self.registry.code_mode_tool_summaries(),
            ),
        };
        let overridden;
        let nested = if mcp_description_override.is_some() {
            overridden = self
                .registry
                .render_nested(&catalog.ordered, mcp_description_override);
            &overridden[..]
        } else {
            &catalog.ordered[..]
        };
        let exposure = self.exposure.unwrap_or_default();
        let mut native = if exposure.is_available_in_code_mode()
            && (!self.prefer_direct
                || !nested.is_empty()
                || !self.registry.providers.is_empty()
                || self.executors.is_some())
        {
            vec![crate::code_mode_spec::python_spec_for_session(
                self.prefer_direct,
                nested,
                &provider_summaries,
                self.deferred_tools_guidance_enabled,
                exposure == ToolExposure::CodeModeOnly,
                self.python_environment_note.as_deref(),
                self.context.bash_timeout_ms(),
            )]
        } else {
            Vec::new()
        };
        if !native.is_empty()
            && let Some(pins) = &self.text_pins
            && !crate::sim::mutated(crate::sim::Mutation::CodeModePinsSkipped)
        {
            crate::pins::pin_code_mode(
                pins.as_ref(),
                &mut native,
                &(
                    nested,
                    &provider_summaries,
                    self.deferred_tools_guidance_enabled,
                    exposure == ToolExposure::CodeModeOnly,
                    self.python_environment_note.as_deref(),
                ),
                self.prefer_direct,
            );
        }
        if self.is_code_only() && self.registry.direct_definitions().next().is_none() {
            return native;
        }
        let mut direct_definitions: Vec<ToolDefinition> = self
            .registry
            .direct_definitions()
            .filter(|definition| !matches!(definition, ToolDefinition::ToolSearch { .. }))
            .cloned()
            .collect();
        if !crate::sim::mutated(crate::sim::Mutation::DirectToolsUnsorted) {
            crate::code_mode_order::sort_definitions(&mut direct_definitions);
        }
        let mut direct = group_direct_code_mode_definitions(
            direct_definitions,
            &catalog.names,
            &self.registry.policies,
            self.prefer_direct,
        );
        direct.extend(
            self.registry
                .direct_definitions()
                .filter(|definition| matches!(definition, ToolDefinition::ToolSearch { .. }))
                .cloned(),
        );
        if self.prefer_direct {
            direct.append(&mut native);
            return direct;
        }
        native.append(&mut direct);
        native
    }

    pub(crate) fn model_contract(
        &self,
        session_id: &str,
    ) -> (Vec<ToolDefinition>, Vec<(String, String)>) {
        let hand = self.known_catalog(session_id);
        (
            self.specs_for(
                hand.as_deref(),
                self.binding(session_id).as_ref().map(|v| v.lines.as_str()),
            ),
            self.registry.code_mode_tool_names(hand.as_deref()),
        )
    }

    #[must_use]
    pub fn supports_parallel_tool_calls(&self, name: &str) -> bool {
        if name == code_mode::PYTHON_TOOL_NAME {
            return false;
        }
        self.registry.supports_parallel_tool_calls(name)
    }

    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.registry.contains(name)
    }

    pub fn execute_code<'call>(
        &'call self,
        source: &'call str,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        Box::pin(self.execute_routed(source, OwnedToolContext::from_context(context), None))
    }

    #[doc(hidden)]
    pub fn execute_code_with_updates<'call>(
        &'call self,
        source: &'call str,
        context: ToolContext<'call>,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        Box::pin(self.execute_routed(
            source,
            OwnedToolContext::from_context(context),
            Some(observer),
        ))
    }

    #[doc(hidden)]
    pub fn execute_code_owned<'call>(
        &'call self,
        source: &'call str,
        context: OwnedToolContext,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        Box::pin(self.execute_routed(source, context, None))
    }

    #[doc(hidden)]
    pub fn execute_code_owned_with_updates<'call>(
        &'call self,
        source: &'call str,
        context: OwnedToolContext,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        Box::pin(self.execute_routed(source, context, Some(observer)))
    }

    pub fn wait_for_code<'call>(
        &'call self,
        input: &'call str,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        Box::pin(async move {
            self.wait_for_code_with_updates(input, context, &mut IgnoreUpdates)
                .await
        })
    }

    #[doc(hidden)]
    pub fn wait_for_code_with_updates<'call>(
        &'call self,
        input: &'call str,
        context: ToolContext<'call>,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<CodeModeExecution, crate::embedded::CodeModeHostError>,
    > {
        Box::pin(async move {
            let input = self
                .output_budget
                .map_or(std::borrow::Cow::Borrowed(input), |tokens| {
                    code_mode::wait_budgeted(input, tokens)
                });
            let input = input.as_ref();
            let Some(executors) = &self.executors else {
                return Ok(self
                    .code_mode
                    .wait_with_updates(input, context, observer)
                    .await);
            };
            let input = self
                .cell_yield
                .map_or(std::borrow::Cow::Borrowed(input), |after| {
                    code_mode::wait_yielding(input, after)
                });
            let input = input.as_ref();
            let session_id = context.session_id();
            self.track(session_id);
            let places = executors.wait_route(session_id);
            let remaining = places.len();
            let mut failure = None;
            let mut missing = None;
            for (index, place) in places.into_iter().enumerate() {
                let execution = match &place {
                    None => {
                        self.code_mode
                            .wait_with_updates(input, context, &mut *observer)
                            .await
                    }
                    Some(name) => {
                        let waited = executors
                            .wait_on(name, input, context, &mut *observer)
                            .await;
                        match waited {
                            Ok(execution) => execution,
                            Err(error) => {
                                failure = Some(error);
                                continue;
                            }
                        }
                    }
                };
                if CodeModeExecutors::missing_cell(&execution) && index + 1 < remaining {
                    missing = Some(execution);
                    continue;
                }
                if place.is_none() {
                    executors.record(session_id, None, &execution);
                }
                return Ok(execution);
            }
            Ok(match (missing, failure) {
                (Some(execution), _) => execution,
                (None, Some(error)) => CodeModeExecutors::failed(&error),
                (None, None) => CodeModeExecutors::failed(&CodeModeHostError::new(
                    "no Code Mode placement is available for this session",
                )),
            })
        })
    }

    pub fn recover_code<'call>(
        &'call self,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<Option<CodeModeExecution>, crate::embedded::CodeModeHostError>,
    > {
        Box::pin(async move {
            let Some(executors) = &self.executors else {
                return Ok(None);
            };
            self.track(context.session_id());
            match executors.recover(context).await {
                Err(error)
                    if error.is_unsent() && (self.opened_on.is_none() || self.hand_changed()) =>
                {
                    Ok(None)
                }
                other => other,
            }
        })
    }

    pub fn execute_tool<'call>(
        &'call self,
        name: &'call str,
        input: ToolInput,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<
        'call,
        Result<ToolOutput, crate::embedded::CodeModeHostError>,
    > {
        Box::pin(async move {
            if !self.registry.brain_owned(name)
                && self
                    .executors
                    .as_ref()
                    .and_then(CodeModeExecutors::required_executor)
                    .is_some()
            {
                return Ok(match crate::embedded::runtime::hand_input(name, input) {
                    Ok(input) => self.execute_nested_tool(name, input, context).await,
                    Err(output) => output,
                });
            }
            if self.registry.workspace_tool(name)
                && let Placement::Hand(hand) = self.placement(context.session_id())
            {
                if let Some(executors) = &self.executors
                    && (self.exposure.unwrap_or_default() == ToolExposure::DirectOnly
                        || (self.prefer_direct
                            && self
                                .registry
                                .direct_definitions()
                                .any(|tool| tool.name() == name)))
                {
                    return Ok(match crate::embedded::runtime::hand_input(name, input) {
                        Ok(input) => executors.call_on(&hand.name, name, input, context).await,
                        Err(output) => output,
                    });
                }
                return Ok(ToolOutput::error(format!(
                    "Code Mode for this session runs on hand {}; call `tools.call({name:?}, ...)` inside `python` to run it there. No direct handler was invoked.",
                    hand.name
                )));
            }
            Ok(self.registry.execute_direct(name, input, context).await)
        })
    }

    #[doc(hidden)]
    pub fn execute_nested_tool<'call>(
        &'call self,
        name: &'call str,
        input: Value,
        context: ToolContext<'call>,
    ) -> nanocode_sync::future::BoxFuture<'call, ToolOutput> {
        if !self.registry.brain_owned(name)
            && let Some(executors) = &self.executors
            && let Some(hand) = executors.required_executor()
        {
            self.track(context.session_id());
            return Box::pin(async move {
                match nanocode_code_mode::embedded::take_hand(false, false, input) {
                    Ok((_, Some(target))) if target != hand.as_ref() => ToolOutput::error(format!(
                        "only replacement hand `{hand}` is available; nothing was dispatched"
                    )),
                    Ok((input, _)) => executors.call_on(&hand, name, input, context).await,
                    Err(output) => output,
                }
            });
        }
        Box::pin(self.registry.execute_nested(name, input, context))
    }
}

fn group_direct_code_mode_definitions(
    definitions: Vec<ToolDefinition>,
    code_mode_names: &HashSet<String>,
    policies: &[Arc<dyn crate::CodeModeToolPolicy>],
    prefer_direct: bool,
) -> Vec<ToolDefinition> {
    let mut grouped = Vec::<ToolDefinition>::new();
    for definition in definitions {
        let canonical_name = definition.name().to_owned();
        let mut definition = if !prefer_direct && code_mode_names.contains(&canonical_name) {
            crate::policy::augment_direct_definition(policies, definition)
        } else {
            definition
        };
        let Some((namespace, name)) = canonical_name.rsplit_once("__") else {
            grouped.push(definition);
            continue;
        };
        if namespace.is_empty() || name.is_empty() {
            grouped.push(definition);
            continue;
        }
        let ToolDefinition::Function {
            name: direct_name, ..
        } = &mut definition
        else {
            grouped.push(definition);
            continue;
        };
        *direct_name = name.into();
        if let Some(ToolDefinition::Namespace { tools, .. }) = grouped.iter_mut().find(
            |group| matches!(group, ToolDefinition::Namespace { name, .. } if &**name == namespace),
        ) {
            tools.push(definition);
        } else {
            grouped.push(ToolDefinition::namespace(
                namespace,
                format!("Tools in the {namespace} namespace."),
                [definition],
            ));
        }
    }
    grouped
}

impl NativeToolRuntimeControl {
    fn sessions(&self) -> Vec<Arc<str>> {
        self.sessions
            .read(|sessions| sessions.iter().cloned().collect())
    }

    fn remote(&self) -> Vec<(Arc<str>, Arc<dyn CodeModeHost>)> {
        let Some(executors) = &self.executors else {
            return Vec::new();
        };
        self.sessions()
            .into_iter()
            .flat_map(|session| {
                executors
                    .touched(&session)
                    .into_iter()
                    .map(move |host| (Arc::clone(&session), host))
            })
            .collect()
    }

    fn settle_cells(&self) {
        if let Some(executors) = &self.executors {
            for session in self.sessions() {
                executors.settle_cells(&session);
            }
        }
    }

    pub fn quiet(&self) -> bool {
        self.code_mode.quiet()
            && self
                .remote()
                .iter()
                .all(|(session, host)| host.quiet(session))
            && self
                .workspace
                .iter()
                .flat_map(|workspace| workspace.tools())
                .all(|tool| tool.running_tasks().is_empty())
    }

    pub fn settle_preempt(&self) {
        self.code_mode.settle_preempt();
        for (session, host) in self.remote() {
            host.settle_preempt(&session);
        }
    }

    pub fn preempt_turn<'call>(&'call self) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            self.code_mode.preempt_turn();
            let Some(executors) = &self.executors else {
                return;
            };
            for session in self.sessions() {
                if let Err(error) = executors.preempt_turn(&session).await {
                    nanocode_trace::warn!(target: "nanocode_code_mode", %error, "remote Code Mode preemption failed");
                }
            }
        })
    }

    #[doc(hidden)]
    pub fn begin_turn(&self) {
        let _ = self
            .current_turn
            .try_update(Ordering::AcqRel, Ordering::Acquire, |turn| {
                Some(turn.saturating_add(1))
            });
        self.code_mode.begin_turn();
        if !crate::sim::mutated(crate::sim::Mutation::TurnKeepsMetadata) {
            self.metadata.release();
        }
        for (session, host) in self.remote() {
            host.begin_turn(&session);
        }
    }

    pub fn detach_turn_with_updates<'call>(
        &'call self,
        observer: &'call mut (dyn FnMut(&str) -> Box<dyn CodeModeObserver> + Send),
    ) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            let turn_id = self.current_turn.load(Ordering::Acquire);
            self.code_mode.detach_turn(turn_id, &mut *observer).await;
            for (session, host) in self.remote() {
                host.detach_turn(&session, &mut *observer);
            }
        })
    }

    #[doc(hidden)]
    pub fn cancel_turn<'call>(&'call self) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            let turn_id = self.current_turn.load(Ordering::Acquire);
            self.code_mode.terminate_turn(turn_id, None).await;
            for (session, host) in self.remote() {
                if let Err(error) = host.cancel_turn(&session).await {
                    nanocode_trace::warn!(target: "nanocode_code_mode", %error, "remote Code Mode turn cancellation failed");
                }
            }
            self.settle_cells();
        })
    }

    pub fn cancel_turn_with_updates<'call>(
        &'call self,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            let turn_id = self.current_turn.load(Ordering::Acquire);

            self.code_mode
                .terminate_turn(turn_id, Some(&mut *observer))
                .await;
            for (session, host) in self.remote() {
                if let Err(error) = host
                    .cancel_turn_with_updates(&session, &mut *observer as &mut dyn CodeModeObserver)
                    .await
                {
                    nanocode_trace::warn!(target: "nanocode_code_mode", %error, "remote Code Mode turn cancellation failed");
                }
            }
            self.settle_cells();
        })
    }

    async fn release_local(&self) {
        self.code_mode.terminate_all(None).await;
        if let Some(workspace) = &self.workspace {
            workspace.cancel().await;
        }
    }

    #[doc(hidden)]
    pub fn cancel<'call>(&'call self) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            self.release_local().await;
            for (session, host) in self.remote() {
                if let Err(error) = host.cancel(&session).await {
                    nanocode_trace::warn!(target: "nanocode_code_mode", %error, "remote Code Mode cancellation failed");
                }
            }
            self.settle_cells();
        })
    }

    pub fn cancel_with_updates<'call>(
        &'call self,
        observer: &'call mut dyn CodeModeObserver,
    ) -> nanocode_sync::future::BoxFuture<'call, ()> {
        Box::pin(async move {
            self.code_mode.terminate_all(Some(&mut *observer)).await;
            if let Some(workspace) = &self.workspace {
                workspace.cancel().await;
            }
            for (session, host) in self.remote() {
                if let Err(error) = host
                    .cancel_with_updates(&session, &mut *observer as &mut dyn CodeModeObserver)
                    .await
                {
                    nanocode_trace::warn!(target: "nanocode_code_mode", %error, "remote Code Mode cancellation failed");
                }
            }
            self.settle_cells();
        })
    }
}

pub(super) fn record_tool_content(span: &nanocode_trace::Span, kind: &'static str, content: &str) {
    span.in_scope(|| {
        info!(
            target: "nanocode_code_mode",
            content_kind = kind,
            content,
            "tool content"
        );
    });
}

pub(super) fn panicked_tool_output(
    span: &nanocode_trace::Span,
    payload: Box<dyn Any + Send>,
) -> ToolOutput {
    let message = crate::panic_message(payload);
    record_tool_content(span, "tool.panic", &message);
    nanocode_code_mode::embedded::tool_panicked()
}

pub(super) fn tool_execution_span(
    name: &str,
    context: ToolContext<'_>,
    arguments_bytes: usize,
    arguments_kind: &'static str,
    arguments_count: usize,
    argument_keys: &str,
) -> nanocode_trace::Span {
    info_span!(
        target: "nanocode_code_mode",
        "tool.execute",
        otel.kind = "internal",
        otel.status_code = nanocode_trace::field::Empty,
        tool.name = name,
        session.id = context.session_id(),
        tool.call_id = context.call_id(),
        tool.arguments.bytes = arguments_bytes,
        tool.arguments.kind = arguments_kind,
        tool.arguments.count = arguments_count,
        tool.arguments.keys = argument_keys,
        tool.admission = nanocode_trace::field::Empty,
        tool.admission.wait_ns = nanocode_trace::field::Empty,
        tool.hand = nanocode_trace::field::Empty,
        process.exit.code = nanocode_trace::field::Empty,
        process.running = nanocode_trace::field::Empty,
        process.wall_time_ms = nanocode_trace::field::Empty,
        shell.session.id = nanocode_trace::field::Empty,
        tool.output.bytes = nanocode_trace::field::Empty,
        tool.output.original_tokens = nanocode_trace::field::Empty,
        status = nanocode_trace::field::Empty,
        duration_ns = nanocode_trace::field::Empty,
    )
}

pub(super) struct OpenToolSpan {
    span: nanocode_trace::Span,
    opened_at: std::time::Instant,
    finished: bool,
}

impl OpenToolSpan {
    pub(super) fn new(span: &nanocode_trace::Span) -> Self {
        Self {
            span: span.clone(),
            opened_at: nanocode_platform::now(),
            finished: false,
        }
    }

    pub(super) fn finish(
        mut self,
        started_at: std::time::Instant,
        execution: &ToolOutput,
        output_content: Option<&str>,
    ) {
        finish_tool_execution_span(&self.span, started_at, execution, output_content);
        self.finished = true;
    }

    pub(super) fn refuse(self, execution: &ToolOutput) {
        let opened_at = self.opened_at;
        self.finish(opened_at, execution, None);
    }
}

impl Drop for OpenToolSpan {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.span.record("status", "cancelled");
        self.span.record("otel.status_code", "ERROR");
        self.span.record(
            "duration_ns",
            u64::try_from(nanocode_platform::elapsed(self.opened_at).as_nanos())
                .unwrap_or(u64::MAX),
        );
    }
}

pub(super) fn finish_tool_execution_span(
    span: &nanocode_trace::Span,
    started_at: std::time::Instant,
    execution: &ToolOutput,
    output_content: Option<&str>,
) {
    if let Some(output_content) = output_content {
        record_tool_content(span, "tool.output", output_content);
        span.record("tool.output.bytes", output_content.len());
    }
    span.record(
        "status",
        if execution.success {
            "completed"
        } else {
            "failed"
        },
    );
    span.record(
        "otel.status_code",
        if execution.success { "OK" } else { "ERROR" },
    );
    span.record(
        "duration_ns",
        u64::try_from(nanocode_platform::elapsed(started_at).as_nanos()).unwrap_or(u64::MAX),
    );
    if let Some(process) = execution.process_trace() {
        if let Some(exit_code) = process.exit_code {
            span.record("process.exit.code", exit_code);
        }
        span.record("process.running", process.session_id.is_some());
        span.record("process.wall_time_ms", process.wall_time_seconds * 1_000.0);
        if let Some(session_id) = process.session_id {
            span.record("shell.session.id", session_id);
        }
        span.record("tool.output.bytes", process.output_bytes);
        if let Some(original_token_count) = process.original_token_count {
            span.record("tool.output.original_tokens", original_token_count);
        }
    }
}

#[cfg(all(test, unix))]
mod pyrepl_tests {
    use super::*;
    use crate::embedded::{CodeModeObserver, CodeModeUpdate, HostFuture, OwnedToolContext};
    use crate::{FunctionHandler, FunctionTool, Tools};
    use nanocode_tool_contracts::ToolOutputBody;
    use serde_json::{Value, json};
    use std::{ffi::OsString, path::PathBuf};

    fn run_async<F: std::future::Future>(future: F) -> F::Output {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("executor runtime")
            .block_on(future)
    }

    struct RecordingObserver {
        started: Vec<(String, String, Value)>,
        completed: Vec<(String, String, bool)>,
    }

    impl RecordingObserver {
        const fn new() -> Self {
            Self {
                started: Vec::new(),
                completed: Vec::new(),
            }
        }
    }

    impl CodeModeObserver for RecordingObserver {
        fn update(&mut self, update: CodeModeUpdate<'_>) {
            match update {
                CodeModeUpdate::NestedCallStarted {
                    call_id,
                    name,
                    input,
                } => {
                    self.started
                        .push((call_id.to_owned(), name.to_owned(), input.clone()));
                }
                CodeModeUpdate::NestedCallCompleted(call) => {
                    self.completed
                        .push((call.call_id.clone(), call.name.clone(), call.success));
                }
                CodeModeUpdate::Notification(_) => {}
            }
        }
    }

    fn text_of(body: &ToolOutputBody) -> String {
        match body {
            ToolOutputBody::Text(text) => text.clone(),
            ToolOutputBody::Content(items) => items
                .iter()
                .filter_map(|item| match item {
                    nanocode_tool_contracts::ToolOutputContent::InputText { text } => {
                        Some(text.as_str())
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    struct TempDir(PathBuf);

    impl std::ops::Deref for TempDir {
        type Target = std::path::Path;

        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl AsRef<std::ffi::OsStr> for TempDir {
        fn as_ref(&self) -> &std::ffi::OsStr {
            self.0.as_os_str()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let result = std::fs::remove_dir_all(&self.0);
            if !std::thread::panicking() {
                result.expect("remove pyrepl test home");
            }
        }
    }

    fn temp_dir(tag: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-pyrepl-{tag}-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        TempDir(dir)
    }

    fn test_pyrepl_context(
        home: &std::path::Path,
        commands: Option<nanocode_process::CommandPolicy>,
    ) -> Arc<nanocode_home::SessionContext> {
        let mut context = nanocode_home::SessionContext::from_process_env(
            home.to_path_buf(),
            nanocode_home::SessionSettings::default(),
            nanocode_home::SessionShell::System(nanocode_home::shell::default_shell_path().into()),
            commands,
        );
        context.pyrepl =
            code_mode::pyrepl::discover_pyrepl_bin(&context.environment).map(|executable| {
                nanocode_home::Python {
                    worker: nanocode_home::PythonWorker {
                        executable,
                        arguments: Vec::new(),
                        lease: nanocode_home::PythonLease::Session,
                    },
                    host: Arc::new(nanocode_process::NativePythonHost),
                }
            });
        Arc::new(context)
    }

    fn allow() -> Option<nanocode_process::CommandPolicy> {
        Some(Arc::new(|_, _| Ok(())))
    }

    #[test]
    fn native_pyrepl_refuses_without_command_policy() {
        let home = temp_dir("fail-closed");
        let session_id = format!("pyrepl-fail-closed-{}", nanocode_platform::uuid_v4());

        run_async(async {
            let tools = Tools::builder().without_defaults().build().expect("tools");
            let context = test_pyrepl_context(&home, None);
            let runtime = ToolRuntime::new_with_tools(&home, Vec::new(), &tools, context);
            let refused = runtime
                .execute_code_owned(
                    "print('should not run')",
                    OwnedToolContext::new("test", &session_id, "call-1", Arc::default(), 4096),
                )
                .await
                .expect("refusal outcome");
            assert!(!refused.success);
            assert_eq!(
                text_of(&refused.output),
                "command refused: session has no command policy"
            );
        });
    }

    #[test]
    fn only_the_owner_can_create_or_retire_an_inherited_python_lease() {
        let home = temp_dir("inherited");
        let lease = home.join("owner.lease");
        let mut context = test_pyrepl_context(&home, allow());
        let config = Arc::get_mut(&mut context).unwrap();
        config.pyrepl.as_mut().unwrap().worker.lease =
            nanocode_home::PythonLease::Inherited(lease.clone());

        run_async(async {
            let tools = Tools::builder().without_defaults().build().unwrap();
            let runtime =
                ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));
            let session = "borrower";
            let session_lease = home.join("pyrepl").join(format!("{session}.lease"));
            let cell = async |code: &str| {
                let context = OwnedToolContext::new("test", session, "call", Arc::default(), 4096);
                runtime.execute_code_owned(code, context).await.unwrap()
            };
            let assert_missing = async || {
                let refused = cell("print(1)").await;
                assert!(!refused.success);
                assert!(text_of(&refused.output).contains("inherited Python lease"));
                assert!(!lease.exists());
            };

            assert_missing().await;
            std::fs::File::create_new(&lease).unwrap();
            let first = cell("x = 41").await;
            assert!(first.success, "{}", text_of(&first.output));
            assert!(!session_lease.exists());
            code_mode::pyrepl::retire_lease(&context, session).unwrap();
            assert!(lease.is_file());
            let next = cell("print(x + 1)").await;
            assert!(next.success, "{}", text_of(&next.output));
            assert_eq!(text_of(&next.output).trim(), "42");
            assert!(!session_lease.exists());

            std::fs::remove_file(&lease).unwrap();
            assert_missing().await;
        });
    }

    #[test]
    fn native_pyrepl_persists_state_across_calls_restarts_and_timeout() {
        let home = temp_dir("state");
        let session_id = format!("pyrepl-state-{}", nanocode_platform::uuid_v4());
        let context = test_pyrepl_context(&home, allow());

        run_async(async {
            let tools = Tools::builder().without_defaults().build().expect("tools");
            let runtime =
                ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));

            assert!(!runtime.supports_parallel_tool_calls("python"));
            let specs = runtime.model_specs(&session_id);
            let py_spec = specs
                .iter()
                .find(|d| d.name() == "python")
                .expect("python spec advertised");
            assert!(!specs.iter().any(|d| matches!(d.name(), "exec" | "wait")));
            let schema = py_spec.parameters().expect("python schema").as_value();
            assert!(!schema.to_string().contains("exclusiveMinimum"));

            let mut obs = RecordingObserver::new();
            let call1 = runtime
                .execute_code_owned_with_updates(
                    &json!({"description": "Set x", "code": "x = 41"}).to_string(),
                    OwnedToolContext::new(
                        "test-model",
                        &session_id,
                        "call-1",
                        Arc::default(),
                        4096,
                    ),
                    &mut obs,
                )
                .await
                .expect("call 1");
            assert!(call1.success, "call 1 failed: {}", text_of(&call1.output));

            let call2 = runtime
                .execute_code_owned_with_updates(
                    &json!({"description": "Print next value", "code": "print(x + 1)"}).to_string(),
                    OwnedToolContext::new(
                        "test-model",
                        &session_id,
                        "call-2",
                        Arc::default(),
                        4096,
                    ),
                    &mut obs,
                )
                .await
                .expect("call 2");
            assert!(call2.success, "call 2 failed: {}", text_of(&call2.output));
            assert_eq!(text_of(&call2.output).trim(), "42");

            let runtime2 =
                ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));
            let call3 = runtime2
                .execute_code_owned_with_updates(
                    &json!({"description": "Double x", "code": "x * 2"}).to_string(),
                    OwnedToolContext::new(
                        "test-model",
                        &session_id,
                        "call-3",
                        Arc::default(),
                        4096,
                    ),
                    &mut obs,
                )
                .await
                .expect("call 3");
            assert!(call3.success, "call 3 failed: {}", text_of(&call3.output));
            assert_eq!(text_of(&call3.output).trim(), "82");

            let timed_out = runtime2
                .execute_code_owned_with_updates(
                    &json!({"description": "Sleep past timeout", "code": "import time; time.sleep(10)", "timeout": 0.4}).to_string(),
                    OwnedToolContext::new(
                        "test-model",
                        &session_id,
                        "call-4",
                        Arc::default(),
                        4096,
                    ),
                    &mut obs,
                )
                .await
                .expect("call 4");
            assert!(!timed_out.success);
            let after_timeout = runtime2
                .execute_code_owned_with_updates(
                    &json!({"description": "Add ten", "code": "x + 10"}).to_string(),
                    OwnedToolContext::new(
                        "test-model",
                        &session_id,
                        "call-5",
                        Arc::default(),
                        4096,
                    ),
                    &mut obs,
                )
                .await
                .expect("call 5");
            assert!(
                after_timeout.success,
                "after timeout failed: {}",
                text_of(&after_timeout.output)
            );
            assert_eq!(text_of(&after_timeout.output).trim(), "51");

            let restarted = runtime2
                .execute_code_owned_with_updates(
                    &json!({"description": "Restart and check state", "code": "'x' in globals()", "restart": true}).to_string(),
                    OwnedToolContext::new(
                        "test-model",
                        &session_id,
                        "call-6",
                        Arc::default(),
                        4096,
                    ),
                    &mut obs,
                )
                .await
                .expect("call 6");
            assert!(
                restarted.success,
                "restart failed: {}",
                text_of(&restarted.output)
            );
            assert!(text_of(&restarted.output).contains("False"));
        });
    }

    #[test]
    fn a_replaced_python_interpreter_is_announced_in_the_next_cell() {
        let home = temp_dir("replaced");
        let session_id = format!("pyrepl-replaced-{}", nanocode_platform::uuid_v4());
        let context = test_pyrepl_context(&home, allow());

        run_async(async {
            let tools = Tools::builder().without_defaults().build().unwrap();
            let open =
                || ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));
            let run = async |runtime: &ToolRuntime, code: &str| {
                let context =
                    OwnedToolContext::new("test", &session_id, "call", Arc::default(), 4096);
                let cell = runtime.execute_code_owned(code, context).await.unwrap();
                (cell.success, text_of(&cell.output))
            };
            let kept = (true, "True\n".to_owned());
            let assert_announced = async |runtime: &ToolRuntime| {
                let (success, text) = run(runtime, "print('x' in globals())").await;
                assert!(success, "{text}");
                assert!(text.contains("interpreter was replaced"), "{text}");
                assert!(text.ends_with("\nFalse\n"), "{text}");
                assert_eq!(run(runtime, "x = 1; print(True)").await, kept);
            };

            let mut runtime = open();
            assert_eq!(run(&runtime, "x = 1; print(True)").await, kept);
            runtime = open();
            assert_eq!(run(&runtime, "print('x' in globals())").await, kept);

            for reopen in [false, true] {
                let abandoned = run(
                    &runtime,
                    "import subprocess; subprocess.run(['sleep', '30'])",
                );
                let limit = std::time::Duration::from_secs(1);
                assert!(nanocode_platform::timeout(limit, abandoned).await.is_err());
                if reopen {
                    runtime = open();
                }
                assert_announced(&runtime).await;
            }

            assert!(!run(&runtime, "import os; os._exit(3)").await.0);
            assert_announced(&runtime).await;
        });
    }

    const PARALLEL_READS: u64 = 3;

    #[derive(Default)]
    struct ReverseReads {
        paths: Atom<std::collections::BTreeMap<String, String>>,
        started: AtomicU64,
        finished: AtomicU64,
        ready: std::sync::atomic::AtomicBool,
    }

    impl FunctionHandler for ReverseReads {
        fn call<'a>(
            &'a self,
            name: &'a str,
            input: Value,
            context: ToolContext<'a>,
        ) -> HostFuture<'a, Result<Value, String>> {
            Box::pin(async move {
                if name == "ready" {
                    self.ready.store(true, Ordering::Release);
                    return Ok(json!({"content": []}));
                }
                let position = self.started.fetch_add(1, Ordering::AcqRel);
                while self.finished.load(Ordering::Acquire) != PARALLEL_READS - 1 - position {
                    nanocode_platform::sleep(std::time::Duration::from_millis(1)).await;
                }
                self.finished.fetch_add(1, Ordering::AcqRel);
                let path = input["file_path"].as_str().ok_or("no path")?;
                self.paths
                    .update(|paths| paths.insert(context.call_id().into(), path.into()));
                Ok(json!({"content": [{
                    "type": "input_image", "detail": "high", "file_id": format!("file-{path}"),
                }]}))
            })
        }
    }

    #[test]
    fn a_cell_stopped_early_labels_its_images_in_call_order() {
        #[derive(Clone, Copy, Debug)]
        enum Stop {
            Interrupt,
            Cancel,
            Reset,
        }
        let home = temp_dir("stopped");
        let context = test_pyrepl_context(&home, allow());
        run_async(async {
            for (stop, says) in [
                (Stop::Interrupt, "The user interrupted this command"),
                (Stop::Cancel, "Python execution cancelled"),
                (Stop::Reset, "Python session reset"),
            ] {
                let handler = Arc::new(ReverseReads::default());
                let tool = |name: &str| {
                    FunctionTool::new(name, name, json!({"type": "object"}), handler.clone())
                        .content_results(true)
                        .parallel_tool_calls(true)
                };
                let tools = Tools::builder()
                    .without_defaults()
                    .tool(tool("Read"))
                    .tool(tool("ready"))
                    .build()
                    .unwrap();
                let runtime =
                    ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));
                let code = format!(
                    "
import time
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor({PARALLEL_READS}) as pool:
    list(pool.map(lambda i: tools.Read(file_path=f'page-{{i}}'), range({PARALLEL_READS})))
tools.ready()
while True:
    try:
        time.sleep(30)
    except BaseException:
        if {}: raise
",
                    if matches!(stop, Stop::Reset) {
                        "False"
                    } else {
                        "True"
                    }
                );
                let mut input = json!({"description": "Read pages in parallel", "code": code});
                if matches!(stop, Stop::Reset) {
                    input["timeout"] = json!(1);
                }
                let input = input.to_string();
                let session = nanocode_platform::uuid_v4().to_string();
                let mut observer = RecordingObserver::new();
                let cell = async {
                    let context =
                        OwnedToolContext::new("test", &session, "call", Arc::default(), 4096);
                    let cell = runtime
                        .execute_code_owned_with_updates(&input, context, &mut observer)
                        .await;
                    handler.ready.store(true, Ordering::Release);
                    cell
                };
                let halt = async {
                    while !handler.ready.load(Ordering::Acquire) {
                        nanocode_platform::sleep(std::time::Duration::from_millis(1)).await;
                    }
                    nanocode_platform::sleep(std::time::Duration::from_millis(50)).await;
                    match stop {
                        Stop::Interrupt => runtime.control().preempt_turn().await,
                        Stop::Cancel => runtime.control().cancel().await,
                        Stop::Reset => {}
                    }
                };
                let limit = std::time::Duration::from_secs(20);
                let (cell, ()) =
                    nanocode_platform::timeout(limit, nanocode_sync::future::join(cell, halt))
                        .await
                        .unwrap_or_else(|_| panic!("{stop:?} did not end the cell"));
                let cell = cell.unwrap();
                assert!(!cell.success);
                let text = text_of(&cell.output);
                assert!(text.contains(says), "{stop:?}: {text}");
                let ToolOutputBody::Content(items) = &cell.output else {
                    panic!("{stop:?} dropped the images: {text}");
                };
                let shown: Vec<String> = items[1..]
                    .iter()
                    .map(|item| match item {
                        nanocode_tool_contracts::ToolOutputContent::InputText { text } => {
                            text.clone()
                        }
                        nanocode_tool_contracts::ToolOutputContent::InputImageFile {
                            file_id,
                            ..
                        } => file_id.clone(),
                        other => panic!("unexpected item {other:?}"),
                    })
                    .collect();
                let paths = handler.paths.get();
                let expected: Vec<String> = observer
                    .started
                    .iter()
                    .filter(|(_, name, _)| name == "Read")
                    .enumerate()
                    .flat_map(|(index, (id, _, input))| {
                        assert!(input.is_null());
                        let path = &paths[id];
                        [
                            format!("[attachment {}: Read \"{path}\"]", index + 1),
                            format!("file-{path}"),
                        ]
                    })
                    .collect();
                assert_eq!(shown, expected, "{stop:?}");
            }
        });
    }

    #[derive(Default)]
    struct EchoHandler(AtomicU64);
    impl FunctionHandler for EchoHandler {
        fn call<'a>(
            &'a self,
            _name: &'a str,
            input: Value,
            _context: ToolContext<'a>,
        ) -> HostFuture<'a, Result<Value, String>> {
            Box::pin(async move {
                self.0.fetch_add(1, Ordering::Relaxed);
                let msg = input["name"].as_str().unwrap_or("");
                if msg == "fail" {
                    return Err("fixture failure".into());
                }
                Ok(Value::String(format!("echo:{msg}")))
            })
        }
    }

    fn echo_tool(handler: Arc<EchoHandler>) -> FunctionTool {
        FunctionTool::new(
            "echo_text",
            "Echo a message",
            json!({
                "type": "object",
                "properties": { "name": { "type": "string" } },
                "required": ["name"]
            }),
            handler,
        )
    }

    #[test]
    fn python_nested_policy_stops_refused_calls_before_dispatch() {
        let home = temp_dir("limits");
        let context = test_pyrepl_context(&home, allow());
        run_async(async {
            let session = nanocode_platform::uuid_v4().to_string();
            for (limit, code, count) in [
                (0, "tools.echo_text(name='blocked')", 0),
                (
                    1,
                    "tools.echo_text(name='first'); tools.call('echo_text',name='second')",
                    1,
                ),
                (
                    1,
                    "try:\n tools.echo_text(name='fail')\nexcept ToolCallError:\n tools.echo_text(name='again')",
                    1,
                ),
            ] {
                let tools = Tools::builder()
                    .without_defaults()
                    .tool(echo_tool(Arc::default()))
                    .nested_call_limit(limit)
                    .cell_guard(code_mode::CellGuard {
                        calls_per_tool: if code.contains("fail") { 2 } else { 1 },
                        refused_before_stop: 1,
                        failing_streak: 1,
                        failing_stall: std::time::Duration::ZERO,
                    })
                    .build()
                    .unwrap();
                let runtime =
                    ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));
                let mut obs = RecordingObserver::new();
                let result = runtime
                    .execute_code_owned_with_updates(
                        &json!({"description": "Try the restricted tool", "code":code,"timeout":5})
                            .to_string(),
                        OwnedToolContext::new("test", &session, "outer", Arc::default(), 4096),
                        &mut obs,
                    )
                    .await
                    .unwrap();
                assert!(!result.success, "{code}");
                assert_eq!(obs.started.len(), count);
                assert_eq!(obs.completed.len(), count);
                assert!(
                    text_of(&result.output).contains("nested"),
                    "{}",
                    text_of(&result.output)
                );
            }
        });
    }

    #[test]
    fn python_dispatch_policy_is_identical_on_native_and_local_cells() {
        let home = temp_dir("dispatch");
        let context = test_pyrepl_context(&home, allow());
        let calls = run_async(async {
            let mut calls = Vec::new();
            for embedded in [false, true] {
                let session = nanocode_platform::uuid_v4().to_string();
                let builder = || Tools::builder().without_defaults();
                for options in [
                    builder(),
                    builder().nested_call_limit(0),
                    builder().cell_guard(code_mode::CellGuard {
                        calls_per_tool: 0,
                        refused_before_stop: 1,
                        failing_streak: 1,
                        failing_stall: std::time::Duration::ZERO,
                    }),
                    builder().cell_journals(code_mode::CellJournals::new()),
                    builder().cell_yield(std::time::Duration::from_secs(1)),
                ] {
                    let handler = Arc::new(EchoHandler::default());
                    let options = if embedded {
                        options.code_mode_host(code_mode::LocalCells::new(Arc::clone(&context)))
                    } else {
                        options
                    };
                    let tools = options.tool(echo_tool(handler.clone())).build().unwrap();
                    let runtime = ToolRuntime::new_with_tools(
                        &home,
                        Vec::new(),
                        &tools,
                        Arc::clone(&context),
                    );
                    let result = runtime
                        .execute_code_owned(
                            "tools.echo_text(name='green')",
                            OwnedToolContext::new("test", &session, "outer", Arc::default(), 4096),
                        )
                        .await;
                    calls.push((
                        handler.0.load(Ordering::Relaxed),
                        result.is_ok_and(|run| run.success),
                    ));
                }
            }
            calls
        });
        let expected = [(1, true), (0, false), (0, false), (0, false), (0, false)];
        assert_eq!(calls, expected.repeat(2));
    }

    #[test]
    fn python_rejects_unimplemented_cell_configuration() {
        let delay = std::time::Duration::from_secs(1);
        let plain = Tools::builder().without_defaults().build().unwrap();
        for tools in [
            Tools::builder()
                .without_defaults()
                .cell_yield(delay)
                .build()
                .unwrap(),
            plain.clone().with_exec_yield(delay),
            plain.with_cell_journals(code_mode::CellJournals::new()),
        ] {
            let context = test_pyrepl_context(&std::env::temp_dir(), None);
            let runtime =
                ToolRuntime::new_with_tools(std::env::temp_dir(), Vec::new(), &tools, context);
            let result = run_async(runtime.execute_code_owned(
                "print(1)",
                OwnedToolContext::new("test", "unsupported", "call", Arc::default(), 4096),
            ));
            assert!(result.is_err());
        }
    }

    #[test]
    fn native_pyrepl_tool_bridge_calls_harness_and_mcp_tools_and_emits_nested_events() {
        let home = temp_dir("bridge");
        let context = test_pyrepl_context(&home, allow());
        let session_id = format!("pyrepl-bridge-{}", nanocode_platform::uuid_v4());

        struct McpAddHandler;
        impl FunctionHandler for McpAddHandler {
            fn call<'a>(
                &'a self,
                _name: &'a str,
                input: Value,
                _context: ToolContext<'a>,
            ) -> HostFuture<'a, Result<Value, String>> {
                Box::pin(async move {
                    let sum = input["a"].as_i64().unwrap_or(0) + input["b"].as_i64().unwrap_or(0);
                    Ok(json!({"sum": sum}))
                })
            }
        }

        run_async(async {
            let mcp_add = FunctionTool::new(
                "mcp__demo__add",
                "Add two numbers via MCP",
                json!({
                    "type": "object",
                    "properties": { "a": { "type": "integer" }, "b": { "type": "integer" } },
                    "required": ["a", "b"]
                }),
                Arc::new(McpAddHandler),
            );
            let tools = Tools::builder()
                .without_defaults()
                .tool(echo_tool(Arc::default()))
                .tool(mcp_add)
                .build()
                .expect("tools");
            let runtime =
                ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));

            let mut obs = RecordingObserver::new();
            let code = r#"
a = tools.echo_text(name="hello", self="x")
b = tools.call("echo_text", name="world", self="y")
c = tools.mcp_demo_add(a=19, b=23)
names = sorted(t["name"] for t in tools.list())
print(json.dumps({"a": a, "b": b, "c": c, "names": names}))
"#;
            let exec = runtime
                .execute_code_owned_with_updates(
                    &json!({"description": "Run harness and MCP tools", "code": code}).to_string(),
                    OwnedToolContext::new(
                        "test-model",
                        &session_id,
                        "parent-call-77",
                        Arc::default(),
                        4096,
                    ),
                    &mut obs,
                )
                .await
                .expect("bridge call");
            assert!(exec.success, "bridge failed: {}", text_of(&exec.output));
            let parsed: Value =
                serde_json::from_str(text_of(&exec.output).trim()).expect("valid JSON output");
            assert_eq!(parsed["a"], "echo:hello");
            assert_eq!(parsed["b"], "echo:world");
            assert_eq!(parsed["c"]["sum"], 42);
            assert_eq!(parsed["names"], json!(["echo_text", "mcp__demo__add"]));

            assert_eq!(obs.started.len(), 3);
            assert_eq!(obs.completed.len(), 3);
            for (call_id, _, _) in &obs.started {
                assert!(
                    call_id.starts_with("parent-call-77/code-"),
                    "unexpected nested call_id: {call_id}"
                );
            }
            assert_eq!(obs.completed[0].1, "echo_text");
            assert_eq!(obs.completed[1].1, "echo_text");
            assert_eq!(obs.completed[2].1, "mcp__demo__add");
            assert!(obs.completed.iter().all(|(_, _, ok)| *ok));
        });
    }

    #[test]
    fn native_pyrepl_preserves_and_redacts_scoped_secrets() {
        let home = temp_dir("policy");
        let session_id = format!("pyrepl-policy-{}", nanocode_platform::uuid_v4());
        let secret_val = "fixture-super-secret-token-987654";
        let mut context = test_pyrepl_context(&home, allow());
        Arc::get_mut(&mut context).expect("sole owner").pass_env = vec![(
            OsString::from("FIXTURE_TEST_TOKEN"),
            OsString::from(secret_val),
        )];
        run_async(async {
            let tools = Tools::builder()
                .without_defaults()
                .process_environment(vec![(
                    OsString::from("FIXTURE_TEST_TOKEN"),
                    OsString::from(secret_val),
                )])
                .build()
                .expect("tools");
            let runtime =
                ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));
            let mut obs = RecordingObserver::new();

            let allowed = runtime
                .execute_code_owned_with_updates(
                    &json!({"description": "Check environment redaction", "code": "out = subprocess.check_output(['echo', 'ALLOWED_PY_CMD'], text=True).strip()\ntok = os.environ.get('FIXTURE_TEST_TOKEN', '')\nprint(out, len(tok), tok)"})
                        .to_string(),
                    OwnedToolContext::new("test-model", &session_id, "allowed", Arc::default(), 4096),
                    &mut obs,
                )
                .await
                .expect("allowed call");
            assert!(
                allowed.success,
                "allowed call failed: {}",
                text_of(&allowed.output)
            );
            let allowed_text = text_of(&allowed.output);
            assert!(allowed_text.contains("ALLOWED_PY_CMD"), "{allowed_text}");
            assert!(
                allowed_text.contains(&secret_val.len().to_string()),
                "secret env var was not preserved in Python: {allowed_text}"
            );
            assert!(
                !allowed_text.contains(secret_val),
                "secret leaked in output: {allowed_text}"
            );
            assert!(
                allowed_text.contains("[REDACTED]"),
                "expected [REDACTED] in output: {allowed_text}"
            );
        });
    }

    fn write_wrapper_worker(path: &std::path::Path, target: &std::path::Path) {
        use std::os::unix::fs::PermissionsExt as _;

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("worker parent dir");
        }
        let escaped = target.to_string_lossy().replace('\'', "'\\''");
        std::fs::write(path, format!("#!/bin/sh\nexec '{escaped}' \"$@\"\n"))
            .expect("write wrapper worker");
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
            .expect("chmod wrapper worker");
    }

    #[test]
    fn pyrepl_runs_cells_after_the_workspace_is_removed_and_names_a_missing_interpreter_or_worker()
    {
        use std::os::unix::fs::PermissionsExt as _;

        let home = temp_dir("spawn-diag");
        let workspace = home.join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace dir");
        let session_id = format!("pyrepl-spawn-diag-{}", nanocode_platform::uuid_v4());
        let tools = Tools::builder().without_defaults().build().expect("tools");

        let context = test_pyrepl_context(&home, allow());
        run_async(async {
            let runtime =
                ToolRuntime::new_with_tools(&workspace, Vec::new(), &tools, Arc::clone(&context));

            let first = runtime
                .execute_code_owned(
                    "x = 41",
                    OwnedToolContext::new("test", &session_id, "call-1", Arc::default(), 4096),
                )
                .await
                .expect("call 1");
            assert!(first.success, "{}", text_of(&first.output));

            std::fs::remove_dir_all(&workspace).expect("remove workspace");

            let notice = format!("pyrepl: the working directory '{}'", workspace.display());
            for (call_id, input, printed) in [
                ("call-2", json!({"description": "Print x", "code": "print(x)"}).to_string(), "41"),
                (
                    "call-3",
                    json!({"description": "Restart and print one", "code": "print(1)", "restart": true}).to_string(),
                    "1",
                ),
            ] {
                let ran = runtime
                    .execute_code_owned(
                        &input,
                        OwnedToolContext::new("test", &session_id, call_id, Arc::default(), 4096),
                    )
                    .await
                    .expect("call without a directory");
                let text = text_of(&ran.output);
                assert!(
                    ran.success
                        && text.contains(&notice)
                        && text.lines().any(|line| line == printed),
                    "expected {printed} and the notice, got: {text}"
                );
            }

            std::fs::create_dir_all(&workspace).expect("recreate workspace");
            let recovered = runtime
                .execute_code_owned(
                    "print(os.getcwd())",
                    OwnedToolContext::new("test", &session_id, "call-4", Arc::default(), 4096),
                )
                .await
                .expect("recovered call");
            assert!(recovered.success, "{}", text_of(&recovered.output));
            assert_eq!(
                std::path::Path::new(text_of(&recovered.output).trim()),
                workspace.canonicalize().expect("canonical workspace")
            );
        });

        let bad_interp = home.join("bad-interp-worker.sh");
        let missing_interp = "/nonexistent-pyrepl-interpreter/sh";
        std::fs::write(&bad_interp, format!("#!{missing_interp}\nexit 0\n"))
            .expect("write bad interp worker");
        std::fs::set_permissions(&bad_interp, std::fs::Permissions::from_mode(0o700))
            .expect("chmod bad interp worker");
        let mut interp_context = test_pyrepl_context(&home, allow());
        Arc::get_mut(&mut interp_context)
            .unwrap()
            .pyrepl
            .as_mut()
            .unwrap()
            .worker
            .executable = bad_interp;
        run_async(async {
            let runtime = ToolRuntime::new_with_tools(
                &workspace,
                Vec::new(),
                &tools,
                Arc::clone(&interp_context),
            );
            let failed = runtime
                .execute_code_owned(
                    "print(1)",
                    OwnedToolContext::new("test", &session_id, "call-interp", Arc::default(), 4096),
                )
                .await
                .expect("missing interp outcome");
            assert!(!failed.success);
            let text = text_of(&failed.output);
            assert!(
                text.contains("missing interpreter")
                    && text.contains(missing_interp)
                    && text.contains("cwd="),
                "expected missing interpreter diagnostic, got: {text}"
            );
        });

        let missing_worker = home.join("missing-worker.py");
        let mut worker_context = test_pyrepl_context(&home, allow());
        Arc::get_mut(&mut worker_context)
            .unwrap()
            .pyrepl
            .as_mut()
            .unwrap()
            .worker
            .executable = missing_worker.clone();
        run_async(async {
            let runtime = ToolRuntime::new_with_tools(
                &workspace,
                Vec::new(),
                &tools,
                Arc::clone(&worker_context),
            );
            let failed = runtime
                .execute_code_owned(
                    "print(1)",
                    OwnedToolContext::new("test", &session_id, "call-worker", Arc::default(), 4096),
                )
                .await
                .expect("missing worker outcome");
            assert!(!failed.success);
            let text = text_of(&failed.output);
            assert!(
                text.contains("worker path")
                    && text.contains(missing_worker.to_string_lossy().as_ref())
                    && !text.contains("missing cwd")
                    && !text.contains("missing interpreter"),
                "expected missing worker path diagnostic, got: {text}"
            );
        });
    }

    #[test]
    fn pyrepl_recovers_after_missing_worker_script_is_restored_across_calls_and_restart() {
        let home = temp_dir("worker-recover");
        let session_id = format!("pyrepl-worker-recover-{}", nanocode_platform::uuid_v4());
        let mut context = test_pyrepl_context(&home, allow());
        let real_pyrepl = context
            .pyrepl
            .as_ref()
            .expect("pyrepl binary")
            .worker
            .executable
            .clone();
        let worker_dir = home.join("worker-cache");
        let worker_path = worker_dir.join("pyrepl-cached.sh");
        write_wrapper_worker(&worker_path, &real_pyrepl);

        Arc::get_mut(&mut context)
            .unwrap()
            .pyrepl
            .as_mut()
            .unwrap()
            .worker
            .executable = worker_path.clone();

        run_async(async {
            let tools = Tools::builder().without_defaults().build().expect("tools");
            let runtime =
                ToolRuntime::new_with_tools(&home, Vec::new(), &tools, Arc::clone(&context));

            let first = runtime
                .execute_code_owned(
                    "x = 41",
                    OwnedToolContext::new("test", &session_id, "call-1", Arc::default(), 4096),
                )
                .await
                .expect("call 1");
            assert!(first.success, "{}", text_of(&first.output));

            std::fs::remove_dir_all(&worker_dir).expect("remove worker cache dir");

            for (call_id, input) in [
                ("call-2", json!({"description": "Print x", "code": "print(x)"}).to_string()),
                (
                    "call-3",
                    json!({"description": "Restart and print one", "code": "print(1)", "restart": true}).to_string(),
                ),
            ] {
                let failed = runtime
                    .execute_code_owned(
                        &input,
                        OwnedToolContext::new("test", &session_id, call_id, Arc::default(), 4096),
                    )
                    .await
                    .expect("missing worker outcome");
                assert!(!failed.success);
                let text = text_of(&failed.output);
                assert!(
                    text.contains("worker path")
                        && text.contains(worker_path.to_string_lossy().as_ref()),
                    "expected missing worker path diagnostic, got: {text}"
                );
            }

            write_wrapper_worker(&worker_path, &real_pyrepl);

            let after_restore = runtime
                .execute_code_owned(
                    "print(x + 1)",
                    OwnedToolContext::new("test", &session_id, "call-4", Arc::default(), 4096),
                )
                .await
                .expect("call 4");
            assert!(
                after_restore.success,
                "recovery call failed: {}",
                text_of(&after_restore.output)
            );
            assert_eq!(text_of(&after_restore.output).trim(), "42");

            let restarted = runtime
                .execute_code_owned(
                    &json!({"description": "Restart and check state", "code": "'x' in globals()", "restart": true}).to_string(),
                    OwnedToolContext::new("test", &session_id, "call-5", Arc::default(), 4096),
                )
                .await
                .expect("call 5");
            assert!(
                restarted.success,
                "restart after recovery failed: {}",
                text_of(&restarted.output)
            );
            assert!(text_of(&restarted.output).contains("False"));
        });
    }
}

#[cfg(test)]
mod mcp_forwarding_tests {
    use super::*;
    use crate::embedded::{CodeModeExecution, HostFuture};
    use crate::{FunctionHandler, FunctionTool, Tools};
    use serde_json::{Value, json};

    struct Unused;

    impl FunctionHandler for Unused {
        fn call<'a>(
            &'a self,
            _name: &'a str,
            _input: Value,
            _context: ToolContext<'a>,
        ) -> HostFuture<'a, Result<Value, String>> {
            Box::pin(async { Err("unused".to_owned()) })
        }
    }

    struct Dispatcher;

    impl DynamicToolProvider for Dispatcher {
        fn code_mode_tools(&self) -> Vec<Arc<dyn Tool>> {
            vec![Arc::new(FunctionTool::new(
                nanocode_tools::MCP_DISPATCH_TOOL,
                "- `alpha`: alpha server",
                json!({"type": "object", "properties": {"op": {"type": "string"}}}),
                Arc::new(Unused),
            ))]
        }

        fn brain_owned(&self) -> bool {
            true
        }
    }

    struct Hand(bool);

    impl CodeModeHost for Hand {
        fn supports_local_tools(&self, _session_id: &str) -> bool {
            true
        }

        fn forwards_mcp(&self, _session_id: &str) -> bool {
            self.0
        }

        fn tool_definitions(
            &self,
            _session_id: &str,
        ) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
            Ok(vec![ToolDefinition::function(
                "bash",
                "Run a shell command",
                json!({"type": "object", "properties": {"command": {"type": "string"}}}),
            )])
        }

        fn execute<'a>(
            &'a self,
            _source: &'a str,
            _context: ToolContext<'a>,
        ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
            Box::pin(async { Err(CodeModeHostError::new("unused")) })
        }
    }

    fn on_hand(forwards: bool) -> (String, Vec<String>) {
        let executors = CodeModeExecutors::new();
        executors.select_prompt_hand("session", Some("hand"));
        executors.insert("hand", Arc::new(Hand(forwards)));
        let tools = Tools::builder()
            .without_defaults()
            .shared_provider(Arc::new(Dispatcher))
            .code_mode_executors(executors)
            .build()
            .expect("tools");
        let context = nanocode_home::SessionContext::new(
            std::env::temp_dir(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        );
        let runtime = NativeToolRuntime::new_with_tools(
            std::env::temp_dir(),
            Vec::new(),
            &tools,
            Arc::new(context),
        );
        let description = runtime
            .model_specs("session")
            .into_iter()
            .find(|spec| spec.name() == "python")
            .expect("python spec")
            .description()
            .to_owned();
        let callbacks = runtime
            .hand_tools("session")
            .expect("facts")
            .callbacks
            .iter()
            .map(|tool| tool.definition().name().to_owned())
            .collect();
        (description, callbacks)
    }

    #[test]
    fn only_a_hand_that_forwards_mcp_gets_server_lines_and_the_dispatcher() {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("executor runtime")
            .block_on(async {
                let (description, callbacks) = on_hand(false);
                assert!(!description.contains("MCP servers"), "{description}");
                assert!(!description.contains("`alpha`"), "{description}");
                assert!(
                    !callbacks
                        .iter()
                        .any(|name| name == nanocode_tools::MCP_DISPATCH_TOOL),
                    "{callbacks:?}"
                );

                let (description, callbacks) = on_hand(true);
                assert!(
                    description.contains(
                        "MCP servers (each starts on its first use):\n- `alpha`: alpha server\n"
                    ),
                    "{description}"
                );
                assert!(
                    callbacks
                        .iter()
                        .any(|name| name == nanocode_tools::MCP_DISPATCH_TOOL),
                    "{callbacks:?}"
                );
            });
    }
}
