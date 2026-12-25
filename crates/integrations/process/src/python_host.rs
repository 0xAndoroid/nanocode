use std::{ffi::OsString, io, path::Path};

use nanocode_executor::process::{ChildStderr, ChildStdout};
use nanocode_io::BufReader;
use nanocode_sync::future::BoxFuture;

use crate::{PolicyCommand, ProcessGroupGuard, SessionContext, SpillOutput};

pub struct NativePythonHost;

impl nanocode_home::PythonHost for NativePythonHost {
    fn environment(&self, context: &SessionContext) -> Vec<(OsString, OsString)> {
        crate::managed_environment(context)
    }

    fn process_group(&self, process_id: u32) -> Box<dyn nanocode_home::ProcessGroup> {
        Box::new(ProcessGroupGuard::new(process_id))
    }

    fn redact(
        &self,
        context: &SessionContext,
        extra: &[(OsString, OsString)],
        stdout: &[u8],
        stderr: &[u8],
    ) -> (Vec<u8>, Vec<u8>) {
        let redactor = crate::output_redactor(context, extra);
        (
            crate::redact_bytes(stdout, &redactor),
            crate::redact_bytes(stderr, &redactor),
        )
    }

    fn capture(
        &self,
        context: &SessionContext,
        extra: &[(OsString, OsString)],
        limit: usize,
        stdout: BufReader<ChildStdout>,
        stderr: ChildStderr,
    ) -> BoxFuture<'static, io::Result<(String, bool)>> {
        let capture = SpillOutput::new(context, limit, &crate::output_redactor(context, extra));
        Box::pin(capture.read_with_truncation(stdout, stderr))
    }

    fn check_command<'a>(
        &'a self,
        context: &'a SessionContext,
        command: PolicyCommand,
        cwd: &'a Path,
    ) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(crate::command_policy::check_command(context, command, cwd))
    }
}

impl nanocode_home::ProcessGroup for ProcessGroupGuard {
    fn disarm(&mut self) {
        Self::disarm(self);
    }
}
