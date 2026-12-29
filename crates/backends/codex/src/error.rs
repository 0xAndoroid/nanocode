use crate::client::ResponseError;
pub use crate::client::transport::ResponsesError;
pub use nanocode_agent_core::{
    CompactionRecovery, ExecutionPolicyDisposition, NanocodeError, Result,
};

#[derive(Debug)]
pub(crate) struct CompactionStalled;

impl CompactionStalled {
    pub(crate) fn into_error(self) -> NanocodeError {
        NanocodeError::Response(nanocode_agent_core::BackendError(Box::new(self)))
    }
}

impl std::fmt::Display for CompactionStalled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("compaction did not bring the context below the auto-compact limit")
    }
}

impl std::error::Error for CompactionStalled {}

impl nanocode_agent_core::BackendFailure for CompactionStalled {
    fn run_failure(&self) -> nanocode_types::events::RunFailure {
        use nanocode_types::events::{RunFailure, RunFailureKind};

        RunFailure::new(RunFailureKind::ContextWindowExceeded)
    }

    fn rejected(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub trait ErrorExt {
    fn responses_error(&self) -> Option<&ResponsesError>;

    fn rejected_request_repair(&self) -> crate::client::__private::RejectedRequestRepair<'_>;
}
impl ErrorExt for NanocodeError {
    fn responses_error(&self) -> Option<&ResponsesError> {
        match self {
            Self::Response(error) => error
                .as_any()
                .downcast_ref::<ResponseError>()
                .and_then(ResponseError::responses_error),
            Self::Shutdown(error) => error.responses_error(),
            _ => None,
        }
    }
    fn rejected_request_repair(&self) -> crate::client::__private::RejectedRequestRepair<'_> {
        use crate::client::__private::RejectedRequestRepair;
        RejectedRequestRepair {
            replace_images: self.requires_image_repair(),
            ..self
                .responses_error()
                .map(RejectedRequestRepair::for_error)
                .unwrap_or_default()
        }
    }
}
