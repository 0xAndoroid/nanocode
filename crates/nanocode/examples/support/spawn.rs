use crate::support::Result;
use nanocode::Nanocode;

pub async fn spawn(
    runtime: &Nanocode,
    backend: &str,
) -> Result<(nanocode::Agent, nanocode::AgentEvents)> {
    Ok(match backend {
        "claude" => {
            runtime
                .spawn()
                .backend::<nanocode::Claude>()
                .model(nanocode::ClaudeModel::Haiku55)
                .build()
                .await?
        }
        "codex" => {
            runtime
                .spawn()
                .backend::<nanocode::Codex>()
                .model(nanocode::Model::Luna)
                .build()
                .await?
        }
        _ => return Err("backend must be claude or codex".into()),
    })
}
