mod body;
mod http;
mod json;
mod plan;
mod project;
#[doc(hidden)]
pub mod sim;
mod sse;
mod subscription;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;
mod wire;

pub use body::ContentsBody;
pub use http::RequestBudget;
pub use http::{
    ADC_LOGIN_COMMAND, Auth, AuthMethod, BodyFacts, Client, ClientError, Endpoint, Failure,
    GoogleConfig, PLAN_USER_AGENT, RetryPolicy, Route, SETUP_COMMAND, SUBSCRIPTION_BASE_URL,
    SUBSCRIPTION_LOGIN_COMMAND, StreamEvent, Trajectory, USER_AGENT_SUBSCRIPTION,
    VERTEX_GLOBAL_LOCATION, classify, error_message, vertex_base_url,
};
pub use json::Json;
pub use nanocode_google_auth::{CredentialKind, GoogleAuth, ProjectSource};
pub use nanocode_http::layer::Sender;
pub use plan::{
    PLAN_CALLBACK_PATH, PLAN_CLIENT_ID_VAR, PLAN_CLIENT_SECRET_VAR, PLAN_LOGIN_COMMAND,
    PLAN_STATE_FILE, PlanAuth, PlanClient, PlanCredentials, PlanLogin, PlanStorage, PlanStore,
};
pub use project::{Discovery, Probe, Project, Projects, STATE_FILE, Saved, Store, VERTEX_SERVICE};
pub use sse::SseDecoder;
#[cfg(not(target_family = "wasm"))]
pub use subscription::antigravity_account_subject;
pub use subscription::{
    ACCOUNT_CHANGED as SUBSCRIPTION_ACCOUNT_CHANGED, SUBSCRIPTION_ACCOUNTS_DIR,
    SUBSCRIPTION_REDIRECT_URI, SUBSCRIPTION_STATE_FILE, SubscriptionAuth, SubscriptionCredentials,
    SubscriptionLogin, SubscriptionStorage, SubscriptionStore, antigravity_account_file_in,
    antigravity_signed_in_accounts, validate_account_name,
};
pub use wire::{
    Content, FunctionCall, FunctionResponse, GenerateResponse, InlineData, Part, Reply, Usage,
    merge_parts,
};

#[cfg(not(target_family = "wasm"))]
fn detach(work: impl Future<Output = ()> + Send + 'static) {
    match nanocode_platform::Handle::try_current() {
        Ok(runtime) => runtime.spawn(work),
        Err(_) => drop(nanocode_platform::spawn_blocking(move || {
            nanocode_platform::block_on(work)
        })),
    }
}

#[cfg(target_family = "wasm")]
fn detach(work: impl Future<Output = ()> + 'static) {
    nanocode_platform::spawn(work);
}
