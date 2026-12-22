use std::{
    future::poll_fn,
    io::Write as _,
    pin::pin,
    sync::{Arc, atomic::Ordering},
};

use nanocode_code_mode::{
    MCP_DISPATCH_TOOL, ToolInput, ToolOutput, ToolOutputBody,
    embedded::{
        CodeModeExecution, CodeModeHostError, CodeModeObserver, CodeModeUpdate, OwnedToolContext,
    },
    remote::{ExecutorOptions, HandActivity, HandBrain, HandCore, RemoteClient, RemoteFrame},
};
use nanocode_sync::{Slot, future::join, mpsc};
use serde_json::{Value, json};

use super::{DIRECT, Effects, poll};
use crate::cellcalls::{
    Clock, InMemoryRemoteLink, RemoteYieldHandHost, TimedBashToolset, cell_context, nested_call,
};

const FRAME: usize = 64 << 20;
const DIRECT_BYTES: usize = 31 << 20;
const BIG_INPUT: usize = 60 << 20;
type Exchange = (usize, usize);
const CASES: [(&str, &[Exchange]); 3] = [
    ("overlap", &[(BIG_INPUT, 20 << 20), (BIG_INPUT, 20 << 20)]),
    (
        "serial",
        &[
            (0, DIRECT_BYTES),
            (0, DIRECT_BYTES),
            (0, DIRECT_BYTES),
            (8 << 20, 13),
        ],
    ),
    (
        "exchange",
        &[(0, DIRECT_BYTES), (0, DIRECT_BYTES), (BIG_INPUT, 16 << 20)],
    ),
];

fn payload(text: &str, tag: &str, bytes: usize) -> bool {
    let [digit] = tag.as_bytes() else {
        return false;
    };
    text.len() == bytes && text.bytes().all(|byte| byte == *digit)
}

const fn route(request: usize) -> &'static str {
    if request == 0 {
        DIRECT
    } else {
        MCP_DISPATCH_TOOL
    }
}

pub(super) fn output(name: &str, input: &ToolInput, id: &str) -> ToolOutput {
    let Some((origin, tag)) = id.rsplit_once("/code-") else {
        return ToolOutput::error("missing call tag");
    };
    let Some(&(request, reply)) = CASES
        .iter()
        .find(|(key, _)| *key == origin)
        .and_then(|(_, steps)| steps.get(tag.parse::<usize>().ok()?))
    else {
        return ToolOutput::error("unknown pressure call");
    };
    if name != route(request)
        || !input.decode_json::<Value>().is_ok_and(|value| {
            value["tag"] == tag
                && value["body"]
                    .as_str()
                    .is_some_and(|body| payload(body, tag, request))
        })
    {
        return ToolOutput::error("wrong pressure input");
    }
    ToolOutput::text(tag.repeat(reply))
}

pub(in crate::cellcalls) fn wire(frame: &RemoteFrame) -> Result<(), CodeModeHostError> {
    let valid = match frame {
        RemoteFrame::CallbackResult {
            result: Ok(value), ..
        } => value.get("uncached").is_none(),
        RemoteFrame::Update { update, .. } => match update.get("completed") {
            Some(call) => {
                call.get("answered").is_none()
                    && call.get("input").is_none()
                    && call.get("output").is_some()
            }
            None => update.get("asked").is_none() && update.get("input").is_some(),
        },
        RemoteFrame::Reply {
            result: Ok(Some(value)),
            ..
        } => value["nested_calls"].as_array().is_some_and(|calls| {
            calls.iter().all(|call| {
                call["delivered"] == true
                    && call.as_object().is_some_and(|fields| fields.len() == 2)
            })
        }),
        _ => true,
    };
    if valid {
        Ok(())
    } else {
        Err(CodeModeHostError::new(
            "callback_inline: missing body or bad delivery marker",
        ))
    }
}

async fn invoke(
    brain: &HandBrain,
    origin: &str,
    index: usize,
    (request, reply): Exchange,
) -> Result<ToolOutput, CodeModeHostError> {
    let tag = index.to_string();
    let context = cell_context("pressure", &format!("{origin}/code-{tag}"));
    let mut call = pin!(brain.execute(
        route(request),
        json!({"tag":tag, "body":tag.repeat(request)}),
        context.as_context()
    ));
    let (held, result) = poll_fn(|cx| {
        let held = brain.callback_usage_for_sim();
        call.as_mut().poll(cx).map(|value| (held, value))
    })
    .await;
    let Some(output) = result.filter(|result| {
        result.success
            && matches!(&result.output, ToolOutputBody::Text(text) if payload(text, &tag, reply))
    }) else {
        return Err(CodeModeHostError::new(format!(
            "callback_handoff: {origin}/{tag} lost {reply}-byte answer"
        )));
    };
    if held.1 < reply as u64 || (origin != "overlap" && held.0 != 0) {
        return Err(CodeModeHostError::new(format!(
            "callback_handoff: {origin}/{tag} wrong waiting/ingress charge {held:?}"
        )));
    }
    Ok(output)
}

pub(in crate::cellcalls) async fn cell(
    brain: &HandBrain,
    context: OwnedToolContext,
    observer: &mut dyn CodeModeObserver,
) -> Result<CodeModeExecution, CodeModeHostError> {
    let origin = context.call_id.as_str();
    let (_, steps) = CASES
        .into_iter()
        .find(|(key, _)| *key == origin)
        .ok_or_else(|| CodeModeHostError::new("unknown pressure case"))?;
    let mut nested_calls = Vec::new();
    if let [first, second] = steps {
        let mut a = pin!(invoke(brain, origin, 0, *first));
        let mut b = pin!(invoke(brain, origin, 1, *second));
        if poll(a.as_mut()).is_ready()
            || poll(b.as_mut()).is_ready()
            || brain.callback_usage_for_sim().0 < (4 * BIG_INPUT) as u64
        {
            return Err(CodeModeHostError::new(
                "callback_handoff: two waiting requests not charged before release",
            ));
        }
        let (a, b) = join(a, b).await;
        a?;
        b?;
    } else {
        for (index, &step) in steps.iter().enumerate() {
            let output = invoke(brain, origin, index, step).await?;
            if index == 0 {
                let mut call = nested_call(0, 1);
                call.call_id = format!("{origin}/code-0");
                call.name = DIRECT.into();
                call.input = json!({"tag":"0","body":""});
                call.structured_result = output.structured_result();
                call.output = output.output;
                observer.update(CodeModeUpdate::NestedCallStarted {
                    call_id: &call.call_id,
                    name: DIRECT,
                    input: &call.input,
                });
                nested_calls.push(call);
            }
        }
    }
    for call in &nested_calls {
        observer.update(CodeModeUpdate::NestedCallCompleted(call));
    }
    Ok(CodeModeExecution {
        cell: None,
        output: ToolOutputBody::Text(origin.into()),
        success: true,
        nested_calls,
        notifications: Vec::new(),
        truncated: false,
    })
}

pub(in crate::cellcalls) fn run(
    tools: &Arc<TimedBashToolset>,
    clock: &Clock,
    verbose: bool,
) -> Result<(), String> {
    let brain = Arc::new(Slot::default());
    let host = Arc::new(RemoteYieldHandHost {
        brain: brain.clone(),
        tools: tools.clone(),
    });
    let (executor, hand_driver) = HandCore::new(
        host,
        ExecutorOptions::default(),
        HandActivity::new(Vec::new()),
    );
    let (tx, rx) = mpsc::unbounded_channel();
    let connection = executor.connect(tx, FRAME);
    let link = InMemoryRemoteLink {
        limit: Some(FRAME),
        executor,
        connection: connection.id,
        from_hand: Slot::new(Some(rx)),
        blackhole: Arc::default(),
        injected_pragma_seen: Arc::default(),
        await_ms_seen: Arc::default(),
        extend_yield_seen: Arc::default(),
    };
    let (client, driver) = RemoteClient::new(link, None);
    let mut spawned: Vec<nanocode_platform::HostFuture> = vec![
        hand_driver,
        Box::pin(async move {
            let _ = driver.await;
        }),
    ];
    for (origin, steps) in CASES {
        let effects = Arc::new(Effects::default());
        let value = super::execute(
            &client,
            &mut spawned,
            clock,
            cell_context("pressure", origin),
            "callback-pressure",
            &effects,
        )?;
        let hand = brain.take().ok_or("pressure hand never opened")?;
        let usage = (
            client.callback_usage_for_sim(),
            hand.callback_usage_for_sim(),
        );
        brain.put(hand);
        let count = effects.started.load(Ordering::SeqCst);
        if !value.success
            || count != steps.len() as u64
            || count != effects.finished.load(Ordering::SeqCst)
            || usage != ((0, 0), (0, 0))
        {
            return Err(format!(
                "callback_handoff: {origin} effects={count} usage={usage:?}"
            ));
        }
        if origin != "overlap"
            && !matches!(value.nested_calls.as_slice(), [call]
            if call.call_id == format!("{origin}/code-0") && call.name == DIRECT
            && call.input == json!({"tag":"0","body":""})
            && matches!(&call.output, ToolOutputBody::Text(text) if payload(text, "0", DIRECT_BYTES))
            && call.structured_result.as_str().is_some_and(|text| payload(text, "0", DIRECT_BYTES)))
        {
            return Err(format!(
                "callback_inline: {origin} did not restore the update"
            ));
        }
        if verbose {
            let _ = writeln!(
                std::io::stdout(),
                "callback_handoff {origin} verified (input,output) bytes={steps:?} effects={count} usage={usage:?}"
            );
        }
    }
    Ok(())
}
