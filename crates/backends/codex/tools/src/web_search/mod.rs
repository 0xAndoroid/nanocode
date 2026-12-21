pub mod schema;

use nanocode_tools::JsonSchema;
use serde::{Deserialize, Serialize};

pub use schema::commands_schema;

pub const DESCRIPTION: &str = include_str!("web_run_description.md");

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, JsonSchema)]
pub struct SearchCommands {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_query: Option<Vec<SearchQuery>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_query: Option<Vec<SearchQuery>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub open: Option<Vec<OpenOperation>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub click: Option<Vec<ClickOperation>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub find: Option<Vec<FindOperation>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot: Option<Vec<ScreenshotOperation>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub finance: Option<Vec<FinanceOperation>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub weather: Option<Vec<WeatherOperation>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub sports: Option<Vec<SportsOperation>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub time: Option<Vec<TimeOperation>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_length: Option<SearchResponseLength>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct SearchQuery {
    pub q: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub recency: Option<u64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub domains: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct OpenOperation {
    pub ref_id: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineno: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ClickOperation {
    pub ref_id: String,

    pub id: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct FindOperation {
    pub ref_id: String,

    pub pattern: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct ScreenshotOperation {
    pub ref_id: String,

    pub pageno: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct FinanceOperation {
    pub ticker: String,

    pub r#type: FinanceAssetType,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub market: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FinanceAssetType {
    Equity,
    Fund,
    Crypto,
    Index,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct WeatherOperation {
    pub location: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, JsonSchema)]
pub struct SportsOperation {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool: Option<SportsToolName>,

    pub r#fn: SportsFunction,

    pub league: SportsLeague,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub team: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub opponent: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub date_from: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub date_to: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_games: Option<u64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SportsToolName {
    Sports,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SportsFunction {
    Schedule,
    Standings,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SportsLeague {
    Nba,
    Wnba,
    Nfl,
    Nhl,
    Mlb,
    Epl,
    Ncaamb,
    Ncaawb,
    Ipl,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
pub struct TimeOperation {
    pub utc_offset: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SearchResponseLength {
    Short,
    Medium,
    Long,
}

#[cfg(not(target_family = "wasm"))]
pub async fn command_web(
    session_context: &nanocode_home::SessionContext,
    workspace: &std::path::Path,
    commands: &SearchCommands,
) -> Option<Result<String, String>> {
    let settings = &session_context.settings;
    let mut calls = Vec::new();
    if let (Some(argv), Some(queries)) = (&settings.web_search_command, &commands.search_query) {
        calls.extend(queries.iter().map(|query| nanocode_process::WebCommand {
            argv,
            input: &query.q,
            question: None,
        }));
    }
    if let (Some(argv), Some(pages)) = (&settings.web_fetch_command, &commands.open) {
        calls.extend(pages.iter().map(|page| nanocode_process::WebCommand {
            argv,
            input: &page.ref_id,
            question: None,
        }));
    }
    if calls.is_empty() {
        return None;
    }
    Some(nanocode_process::run_web_commands(session_context, workspace, &calls).await)
}

#[cfg(not(target_family = "wasm"))]
struct CommandWeb {
    workspace: std::path::PathBuf,
    session_context: std::sync::Arc<nanocode_home::SessionContext>,
}

#[cfg(not(target_family = "wasm"))]
impl nanocode_tool_host::FunctionHandler for CommandWeb {
    fn call<'a>(
        &'a self,
        _: &'a str,
        input: serde_json::Value,
        _: crate::ToolContext<'a>,
    ) -> nanocode_tool_host::embedded::HostFuture<'a, Result<serde_json::Value, String>> {
        Box::pin(async move {
            let settings = &self.session_context.settings;
            let fields = input.as_object().ok_or("expected hand web operations")?;
            for (field, value) in fields {
                let (command, argument) = match field.as_str() {
                    "search_query" => (&settings.web_search_command, "q"),
                    "open" => (&settings.web_fetch_command, "ref_id"),
                    _ => return Err(format!("unsupported hand web operation: {field}")),
                };
                if let Some(items) = value.as_array()
                    && !items.is_empty()
                    && (command.as_ref().is_none_or(Vec::is_empty)
                        || items.iter().any(|item| {
                            item.as_object().is_some_and(|args| {
                                args.iter()
                                    .any(|(key, arg)| key != argument && !arg.is_null())
                            })
                        }))
                {
                    return Err(format!("unsupported hand web operation: {field}"));
                }
            }
            let commands = serde_json::from_value(input).map_err(|issue| issue.to_string())?;
            command_web(&self.session_context, &self.workspace, &commands)
                .await
                .ok_or("unsupported hand web operation")?
                .map(serde_json::Value::String)
        })
    }
}

#[cfg(not(target_family = "wasm"))]
pub fn command_tool(
    workspace: std::path::PathBuf,
    session_context: std::sync::Arc<nanocode_home::SessionContext>,
) -> nanocode_tool_host::FunctionTool {
    nanocode_tool_host::FunctionTool::new(
        "web__run",
        DESCRIPTION,
        commands_schema(),
        std::sync::Arc::new(CommandWeb {
            workspace,
            session_context,
        }),
    )
}
