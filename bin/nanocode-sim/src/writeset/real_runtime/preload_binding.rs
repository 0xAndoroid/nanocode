use nanocode_durability_core::{
    BlockRef, Fact, FactLog, FactLogs, Input, InputKind, Intent, IntentTarget, ModelOut,
    StoredFact, Value,
};
use nanocode_gatelog::{AtRisk, Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{Extract, GateConfig, GateFacts, Messages, Policy, Tools, Window};
use nanocode_tool_host::effects::EffectClass;
use serde_json::json;
use std::sync::Arc;

struct External;
impl Tools for External {
    fn effect(&self, _: &str) -> EffectClass {
        EffectClass::External
    }
}

fn extract(names: [&str; 2]) -> Arc<dyn Extract> {
    Arc::new(Messages::new(names.map(str::to_owned).into()))
}

async fn append(log: &dyn FactLog, after: u64, fact: StoredFact) -> Result<u64, String> {
    log.append(after, Box::new(move |_, sink| sink.append(fact)))
        .await
        .map_err(|error| error.to_string())
}

async fn record(log: &dyn FactLog, name: &str) -> Result<(), String> {
    let inline = |value| {
        serde_json::value::to_raw_value(&value)
            .map(Value::Inline)
            .map_err(|error| error.to_string())
    };
    let prompt = Fact::Input(Input {
        turn: "turn".into(),
        kind: InputKind::Prompt,
        value: inline(json!("act"))?,
        metadata: inline(json!({}))?,
        hand: None,
        first: None,
        session_id: None,
        item_id: None,
    });
    let input = append(log, 0, prompt).await?;
    let response =
        inline(json!({"content": [{"type":"tool_use", "id":"call", "name":name, "input":{}}]}))?;
    let output = Fact::ModelOut(ModelOut {
        turn: "turn".into(),
        response,
        content: None,
        duration_ns: None,
        attempt: None,
        replayed: false,
        time_to_first_event_ns: None,
        time_to_first_output_ns: None,
    });
    let model_out = append(log, input, output).await?;
    let intent = Fact::Intent(Intent {
        turn: Some("turn".into()),
        call_id: "call".into(),
        tool: name.to_owned(),
        target: IntentTarget::ToolUse(BlockRef {
            model_out,
            block: 0,
        }),
        cell: false,
    });
    append(log, model_out, intent).await.map(drop)
}

pub(super) async fn check(seed: u64) -> Result<(), String> {
    let store = Arc::new(MemoryGates::new());
    let names = ["read", "write"];
    let facts = || {
        GateFacts::new(GateConfig {
            store: store.clone(),
            policy: Policy {
                codec: Codec::Plain,
                at_risk: AtRisk::default(),
                seen: Window::Turns(1),
                thinking: ThinkingRetention::Session,
            },
            extract: extract(names),
            tools: Arc::new(External),
            workspace: None,
        })
    };
    let session = format!("binding-{seed}");
    let name = names[usize::from(!seed.is_multiple_of(2))];
    record(&*facts().log(&session), name).await?;
    let reader = facts();
    reader
        .typed_history(session.clone())
        .await
        .map_err(|e| e.to_string())?
        .ok_or("missing history")?;
    reader
        .bind(&session, &extract([names[1], names[0]]))
        .map_err(|e| e.to_string())?;
    let replay = reader
        .scoped(&session, true)
        .replay()
        .await
        .map_err(|e| e.to_string())?;
    let tools: Vec<_> = replay
        .facts
        .iter()
        .filter_map(|(_, fact)| match fact {
            Fact::Intent(intent) => Some(intent.tool.as_str()),
            _ => None,
        })
        .collect();
    if tools != [name] {
        return Err(format!(
            "preload_binding: recorded {name}, reopened {tools:?}"
        ));
    }
    Ok(())
}
