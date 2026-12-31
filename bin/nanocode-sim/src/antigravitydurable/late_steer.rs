use super::*;
use nanocode_agent_core::NanocodeError;
use nanocode_durability_core::{Sql, SqlRow, SqlStatement, SqlStore, StoreError, StoreFuture};

use crate::writeset::Lite;

const LATE_ANSWER: &str = "LATEANSWER original reply";
const LATE_STEER: &str = "LATESTEER correction";
const WRITE_DELAY: Duration = Duration::from_secs(1);

struct LateSteerSql {
    lite: Arc<Lite>,
    finishing_model: Signal,
    saving_steer: Signal,
}

impl Sql for LateSteerSql {
    fn transaction<'a>(
        &'a self,
        operation: &'static str,
        statements: &'a [SqlStatement<'a>],
    ) -> StoreFuture<'a, Result<Vec<Vec<SqlRow>>, StoreError>> {
        Box::pin(async move {
            let rows = self.lite.transaction(operation, statements).await?;
            let contains = |marker| {
                statements
                    .iter()
                    .flat_map(|statement| &statement.params)
                    .any(|value| value.contains(marker))
            };
            if !self.saving_steer.is_fired() && contains(LATE_STEER) {
                self.saving_steer.fire();
                nanocode_platform::sleep(WRITE_DELAY).await;
            } else if !self.finishing_model.is_fired() && contains(LATE_ANSWER) {
                self.finishing_model.fire();
                nanocode_platform::sleep(WRITE_DELAY).await;
            }
            Ok(rows)
        })
    }

    fn call_bound(&self) -> Option<Duration> {
        Some(WRITE_DELAY)
    }
}

#[derive(Default)]
struct LateSteerSender(AtomicU64);

impl nanocode_http::layer::Sender for LateSteerSender {
    fn send(
        &self,
        _request: nanocode_http::layer::Request,
    ) -> nanocode_http::layer::BoxFuture<
        '_,
        Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
    > {
        self.0.fetch_add(1, Ordering::Relaxed);
        Box::pin(async { Ok(model_response(vec![json!({"text": LATE_ANSWER})], true)) })
    }
}

async fn run_late_steer(wire: Arc<LateSteerSender>) -> Result<(), String> {
    let sql = Arc::new(LateSteerSql {
        lite: Lite::open()?,
        finishing_model: Signal::new(),
        saving_steer: Signal::new(),
    });
    let mut store = SqlStore::shared(Arc::clone(&sql));
    store.migrate().await.map_err(|error| error.to_string())?;
    let store = nanocode::session_store(store).map_err(|error| error.to_string())?;
    let tools = Tools::builder()
        .without_defaults()
        .build()
        .map_err(|error| error.to_string())?;
    let runtime = runtime(wire.clone(), store, None, tools, true)?;
    let (agent, _events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| error.to_string())?;
    let turn = agent
        .prompt(PromptRequest::new(PROMPT).request_id("late-steer-turn"))
        .await
        .map_err(|error| error.to_string())?;
    let control = turn.control();
    let steer = async {
        sql.finishing_model.wait().await;
        control
            .steer_with_id("late-steer".to_owned(), Prompt::new(LATE_STEER))
            .await
    };
    let (result, steer) = nanocode_sync::future::join(turn.result(), steer).await;
    if !sql.saving_steer.is_fired() {
        return Err("the steer did not reach durable storage".to_owned());
    }
    let done = result.map_err(|error| format!("turn: {error}"))?;
    if !matches!(steer, Err(NanocodeError::TurnNotSteerable)) || done.final_message != LATE_ANSWER {
        return Err(format!(
            "expected a rejected steer and the original reply, got {steer:?} and {:?}",
            done.final_message
        ));
    }
    let calls = wire.0.load(Ordering::Relaxed);
    if calls != 1 {
        return Err(format!("expected one model call, got {calls}"));
    }
    Ok(())
}

pub(super) fn simulate(seed: u64) -> (u64, Option<String>) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let wire = Arc::new(LateSteerSender::default());
    let wrong = match epoch(
        seed,
        &clock,
        "antigravity late steer",
        run_late_steer(Arc::clone(&wire)),
    ) {
        (Ended::Finished, Some(Ok(()))) => None,
        (Ended::Finished, Some(Err(error))) => Some(format!("antigravity late steer: {error}")),
        (ended, _) => Some(format!("antigravity late steer: ended {ended:?}")),
    };
    (wire.0.load(Ordering::Relaxed), wrong)
}
