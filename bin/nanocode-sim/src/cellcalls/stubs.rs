macro_rules! plain_hand_host {
    () => {
        fn selects_tools(&self) -> bool {
            false
        }

        fn end_turn<'a>(&'a self, _: &'a str, _: &'a str, _: &'a str) -> HostFuture<'a, ()> {
            Box::pin(async {})
        }

        fn spawn(&self, task: HostFuture<'static, ()>) {
            nanocode_platform::spawn(task);
        }
    };
}

macro_rules! idle_hand_session {
    () => {
        fn wait<'a>(
            &'a self,
            _: &'a str,
            _: OwnedToolContext,
            _: &'a mut dyn CodeModeObserver,
        ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
            Box::pin(async { Err(CodeModeHostError::new("wait unsupported")) })
        }

        fn cancel<'a>(&'a self, _: &'a mut dyn CodeModeObserver) -> HostFuture<'a, ()> {
            Box::pin(async {})
        }

        fn cancel_turn<'a>(&'a self, _: &'a mut dyn CodeModeObserver) -> HostFuture<'a, ()> {
            Box::pin(async {})
        }

        fn detach_turn<'a>(&'a self, _: DetachedObservers<'a>) -> HostFuture<'a, ()> {
            Box::pin(async {})
        }

        fn begin_turn(&self) {}

        fn preempt(&self) -> HostFuture<'_, ()> {
            Box::pin(async {})
        }

        fn settle_preempt(&self) {}

        fn close(&self) -> HostFuture<'_, ()> {
            Box::pin(async {})
        }
    };
}

pub(super) use {idle_hand_session, plain_hand_host};
