pub(in crate::cellcalls) mod pressure;
pub(in crate::cellcalls) mod retire;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use nanocode_code_mode::{
    MCP_DISPATCH_TOOL, Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolOutputBody,
    ToolResult,
    contract::ToolCallFuture,
    embedded::{CodeModeExecution, CodeModeHost, CodeModeHostError, OwnedToolContext},
    remote::{
        HandBrain, RemoteClient, RemoteContext, RemoteFrame, RemoteOperation, RemoteTransport,
        ResumingRequest,
    },
};
use nanocode_sync::{Signal, Slot, mpsc};
use serde_json::json;

use super::super::{Clock, DirectStatus, cell_context, spin_remote};
use super::{Link, ORIGINAL, REPLACEMENT, catalog, poll, resume};

const SEQUENTIAL: u64 = 1025;
const PAYLOAD_BYTES: usize = 128 << 10;
const DIRECT_CALLS: u64 = 2049;
const LARGE: usize = 70 << 20;
const DIRECT: &str = "probe";
const RETIRED: &str = "outcome unknown; result no longer replayable; not retried";

#[derive(Default)]
struct Effects {
    started: AtomicU64,
    finished: AtomicU64,
    release: Signal,
}

struct Probe {
    name: &'static str,
    effects: Arc<Effects>,
    client: Option<RemoteClient>,
    hold: fn(&str) -> bool,
}

impl Probe {
    fn tool(
        name: &'static str,
        effects: &Arc<Effects>,
        client: Option<&RemoteClient>,
        hold: fn(&str) -> bool,
    ) -> Arc<dyn Tool> {
        Arc::new(Self {
            name,
            effects: Arc::clone(effects),
            client: client.cloned(),
            hold,
        })
    }
}

fn hold_code9(call_id: &str) -> bool {
    call_id.ends_with("/code-9")
}

impl Tool for Probe {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(self.name, "probe", json!({"type":"object"}))
    }

    fn execute<'a, 'b, 'c>(
        &'a self,
        input: ToolInput,
        context: ToolContext<'b>,
    ) -> ToolCallFuture<'c, ToolResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        Box::pin(async move {
            self.effects.started.fetch_add(1, Ordering::SeqCst);
            if (self.hold)(context.call_id()) {
                self.effects.release.wait().await;
            }
            if let Some(client) = &self.client
                && client.callback_usage_for_sim().0 == 0
            {
                return Ok(ToolOutput::error("uncharged callback request"));
            }
            self.effects.finished.fetch_add(1, Ordering::SeqCst);
            if context.session_id() == "pressure" {
                return Ok(pressure::output(self.name, &input, context.call_id()));
            }
            if context.session_id() == "large" {
                return Ok(ToolOutput::text("x".repeat(LARGE)));
            }
            if context.call_id().contains("/code-sequential-") {
                return Ok(ToolOutput::text("x".repeat(PAYLOAD_BYTES)));
            }
            Ok(ToolOutput::text("probe payload"))
        })
    }
}

pub(in crate::cellcalls) async fn cell(
    brain: &HandBrain,
    mut context: OwnedToolContext,
) -> Result<CodeModeExecution, CodeModeHostError> {
    let origin = context.call_id.clone();
    for index in 0..SEQUENTIAL {
        context.call_id = format!("{origin}/code-sequential-{index}");
        let output = brain
            .execute(
                MCP_DISPATCH_TOOL,
                json!({"index":index}),
                context.as_context(),
            )
            .await;
        if brain.callback_usage_for_sim() != (0, 0) {
            return Err(CodeModeHostError::new("callback_retire: dispatch retained"));
        }
        if !output.is_some_and(|output| {
            output.success && matches!(output.output, ToolOutputBody::Text(text) if text.len() == PAYLOAD_BYTES)
        }) {
            return Err(CodeModeHostError::new(format!(
                "callback_limit: dispatch result missing at call {index}"
            )));
        }
    }
    for index in 0..DIRECT_CALLS {
        context.call_id = format!("{origin}/code-direct-{index}");
        let output = brain
            .execute(DIRECT, json!({"probe":true}), context.as_context())
            .await;
        if !output.is_some_and(|output| {
            output.success
                && matches!(output.output, ToolOutputBody::Text(text) if text == "probe payload")
        }) {
            return Err(CodeModeHostError::new(format!(
                "callback_limit: direct result missing at call {index}"
            )));
        }
    }
    if brain.callback_usage_for_sim() != (0, 0) {
        return Err(CodeModeHostError::new(
            "callback_retire: direct result retained",
        ));
    }
    Ok(CodeModeExecution {
        cell: None,
        output: ToolOutput::text("done").output,
        success: true,
        nested_calls: Vec::new(),
        notifications: Vec::new(),
        truncated: false,
        provider_media: false,
    })
}

fn execute(
    client: &RemoteClient,
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
    context: OwnedToolContext,
    source: &str,
    effects: &Arc<Effects>,
    observer: &mut DirectStatus,
) -> Result<CodeModeExecution, String> {
    let host = client.clone().into_host(Vec::new());
    let tools = [MCP_DISPATCH_TOOL, DIRECT]
        .into_iter()
        .map(|name| Probe::tool(name, effects, Some(client), hold_code9))
        .collect();
    let mut execute =
        host.execute_with_local_tools(source, context.as_context(), tools, Some(observer));
    spin_remote(
        &mut execute,
        spawned,
        clock,
        None,
        Some((&effects.started, 1)),
    )
    .ok_or("callback cell never settled")?
    .map_err(|issue| issue.to_string())
}

pub(in crate::cellcalls) fn round_trip(
    client: &RemoteClient,
    brain: &Slot<HandBrain>,
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
) -> Result<(), String> {
    let effects = Arc::new(Effects::default());
    execute(
        client,
        spawned,
        clock,
        cell_context("callback", "cell"),
        "callback-probe",
        &effects,
        &mut DirectStatus::default(),
    )?;
    if effects.started.load(Ordering::SeqCst) != SEQUENTIAL + DIRECT_CALLS {
        return Err("callback_limit: sequential calls did not run exactly once".into());
    }
    let brain = brain.take().ok_or("hand never opened")?;
    if client.callback_usage_for_sim() != (0, 0) || brain.callback_usage_for_sim() != (0, 0) {
        return Err("callback_retire: settled cell retained a callback body".into());
    }
    Ok(())
}

fn context(origin: &str) -> RemoteContext {
    RemoteContext::new("session".into(), origin.into(), None)
}

fn callback(id: u64, name: &str) -> RemoteFrame {
    RemoteFrame::Callback {
        id,
        name: name.into(),
        input: json!({"payload": id}),
        freeform: false,
        context: context(&format!("cell/code-{id}")),
        hand: None,
    }
}

fn answers<'a>(
    rx: &mut mpsc::UnboundedReceiver<RemoteFrame>,
    expected: impl IntoIterator<Item = (u64, Option<&'a str>)>,
) -> Result<(), String> {
    let mut wanted: std::collections::BTreeMap<_, _> = expected.into_iter().collect();
    while let Ok(frame) = rx.try_recv() {
        let RemoteFrame::CallbackResult { id, result } = frame else {
            return Err("unexpected non-callback response".into());
        };
        match (wanted.remove(&id), result) {
            (Some(None), Ok(value)) if value["output"] == "probe payload" => {}
            (Some(Some(RETIRED)), Ok(value))
                if value["output"] == RETIRED
                    && value["structured_result"]["outcome"] == "unknown" => {}
            (Some(Some(message)), Err(issue)) if message != RETIRED && issue == message => {}
            (expected, response) => {
                return Err(format!(
                    "callback_replay: id {id} expected {expected:?}, got {response:?}"
                ));
            }
        }
    }
    if let Some(id) = wanted.keys().next() {
        return Err(format!("callback_replay: missing reply for {id}"));
    }
    Ok(())
}

struct Harness {
    client: RemoteClient,
    driver: nanocode_code_mode::embedded::HostFuture<'static, String>,
    replies: mpsc::UnboundedSender<RemoteFrame>,
    sent: mpsc::UnboundedReceiver<RemoteFrame>,
    waiting: Vec<(u64, nanocode_code_mode::remote::ResumedReply)>,
}

impl Harness {
    fn open(pending: Vec<ResumingRequest>, gate: Option<Arc<Signal>>) -> Self {
        let (requests, sent) = mpsc::unbounded_channel();
        let (replies, rx) = mpsc::unbounded_channel();
        let link = Link {
            requests,
            replies: Slot::new(Some(rx)),
            closes_on_restart: false,
            gate,
        };
        let (client, driver, waiting) = RemoteClient::resume_requests(link, None, pending, None);
        Self {
            client,
            driver,
            replies,
            sent,
            waiting,
        }
    }

    fn send(&self, frame: RemoteFrame) -> Result<(), String> {
        self.replies.send(frame).map_err(|issue| issue.to_string())
    }

    fn drive(&mut self) -> Result<(), String> {
        match poll(self.driver.as_mut()) {
            std::task::Poll::Ready(issue) => Err(issue),
            std::task::Poll::Pending => Ok(()),
        }
    }
}

fn stalled() -> Result<(), String> {
    let gate = Arc::new(Signal::new());
    let pending = ["cancelled", "large", "sibling", "dropped"]
        .into_iter()
        .zip(1..)
        .map(|(session, id)| ResumingRequest::Origin {
            id,
            session_id: session.into(),
            call_id: "cell".into(),
            turn_id: None,
        })
        .chain([ResumingRequest::Id(5)])
        .collect();
    let mut h = Harness::open(pending, Some(gate.clone()));
    let effects = Arc::new(Effects::default());
    for session in ["cancelled", "large", "sibling", "dropped"] {
        h.client.adopt(
            &RemoteContext::new(session.into(), "cell".into(), None),
            vec![Probe::tool(MCP_DISPATCH_TOOL, &effects, None, hold_code9)],
        );
    }
    let call = |session: &str, id| RemoteFrame::Callback {
        id,
        name: MCP_DISPATCH_TOOL.into(),
        input: json!({}),
        freeform: false,
        context: RemoteContext::new(session.into(), format!("cell/code-{id}"), None),
        hand: None,
    };
    h.drive()?;
    resume(&mut h.sent, &[1, 2, 3, 4, 5])?;
    h.client
        .notify(RemoteOperation::CancelTurn {
            session_id: "cancelled".into(),
            turn_id: None,
        })
        .map_err(|issue| issue.to_string())?;
    h.drive()?;
    super::dispatched(&mut h.sent)?;
    h.send(call("large", 707))?;
    h.drive()?;
    if effects.finished.load(Ordering::SeqCst) != 1
        || h.client.callback_usage_for_sim().1 < LARGE as u64
        || h.sent.try_recv().is_ok()
    {
        return Err("callback_stall: first delivery did not block".into());
    }
    drop(h.waiting.remove(3));
    h.send(RemoteFrame::Reply {
        id: 3,
        result: Ok(Some(
            json!({"cell":{"origin_call_id":"cell","running":true}}),
        )),
    })?;
    h.drive()?;
    drop(h.waiting.remove(2));
    h.send(call("cancelled", 13))?;
    h.send(call("dropped", 14))?;
    h.send(call("sibling", 9))?;
    h.drive()?;
    h.send(RemoteFrame::Reply {
        id: 5,
        result: Err("unidentified".into()),
    })?;
    effects.release.fire();
    h.drive()?;
    if effects.started.load(Ordering::SeqCst) != 2 || effects.finished.load(Ordering::SeqCst) != 2 {
        return Err("callback_stall: effect after cancel/drop or sibling stalled".into());
    }
    gate.fire();
    h.drive()?;
    let Ok(RemoteFrame::CallbackResult {
        id: 707,
        result: Ok(value),
    }) = h.sent.try_recv()
    else {
        return Err("callback_stall: missing callback response".into());
    };
    if value["output"].as_str().map(str::len) != Some(LARGE) {
        return Err("callback_stall: lost first delivery".into());
    }
    answers(
        &mut h.sent,
        [(13, Some(RETIRED)), (14, Some(RETIRED)), (9, None)],
    )
}

fn resumed() -> Result<(), String> {
    let pending = ["cell", "other"]
        .into_iter()
        .zip([77, 78])
        .map(|(origin, id)| ResumingRequest::Origin {
            id,
            session_id: "session".into(),
            call_id: origin.into(),
            turn_id: None,
        })
        .chain([ResumingRequest::Id(79)])
        .collect();
    let mut h = Harness::open(pending, None);
    let effects = Arc::new(Effects::default());
    h.client.adopt(
        &context("cell"),
        vec![Probe::tool(DIRECT, &effects, None, hold_code9)],
    );
    h.drive()?;
    resume(&mut h.sent, &[77, 78, 79])?;
    h.send(callback(1, DIRECT))?;
    h.send(callback(9, DIRECT))?;
    h.drive()?;
    answers(&mut h.sent, [(1, None)])?;
    let before = h.client.callback_usage_for_sim();
    h.send(RemoteFrame::Reply {
        id: 79,
        result: Err("unidentified".into()),
    })?;
    let mut unknown = callback(5, DIRECT);
    if let RemoteFrame::Callback { context: ctx, .. } = &mut unknown {
        *ctx = context("unidentified/code-5");
    }
    h.send(unknown)?;
    h.drive()?;
    answers(&mut h.sent, [(5, Some(RETIRED))])?;
    if before.0 == 0 || h.client.callback_usage_for_sim() != before {
        return Err("unkeyed reply retired a live sibling".into());
    }
    let other = |id| RemoteFrame::Callback {
        id,
        name: DIRECT.into(),
        input: json!({}),
        freeform: false,
        context: context(&format!("other/code-{id}")),
        hand: None,
    };
    h.send(RemoteFrame::Reply {
        id: 77,
        result: Err("failed".into()),
    })?;
    h.send(callback(2, DIRECT))?;
    h.send(other(3))?;
    effects.release.fire();
    h.drive()?;
    answers(&mut h.sent, [(2, Some(RETIRED)), (3, None)])?;
    h.send(RemoteFrame::Reply {
        id: 78,
        result: Ok(Some(json!({"cell":null,"output":"done","success":true}))),
    })?;
    h.send(other(4))?;
    h.drive()?;
    answers(&mut h.sent, [(4, Some(RETIRED))])?;
    if effects.started.load(Ordering::SeqCst) != 3
        || effects.finished.load(Ordering::SeqCst) != 3
        || h.client.callback_usage_for_sim() != (0, 0)
    {
        return Err("callback_resume: late result, stale invocation or retained body".into());
    }
    Ok(())
}

pub(in crate::cellcalls) fn check() -> Result<(), String> {
    resumed()?;
    stalled()?;
    let mut h = Harness::open(vec![ResumingRequest::Id(80)], None);
    let client = h.client.clone();
    let effects = Arc::new(Effects::default());
    let tools = || {
        [DIRECT, MCP_DISPATCH_TOOL]
            .into_iter()
            .map(|name| Probe::tool(name, &effects, None, hold_code9))
            .collect()
    };
    client.adopt(&context("cell"), tools());
    let host = client.clone().into_host(Vec::new());
    let ctx = cell_context("session", "cell");
    let mut observer = DirectStatus::default();
    let mut execute =
        host.execute_with_local_tools("probe", ctx.as_context(), tools(), Some(&mut observer));
    if poll(execute.as_mut()).is_ready() {
        return Err("callback origin never opened".into());
    }
    h.drive()?;
    resume(&mut h.sent, &[80])?;
    let request = super::dispatched(&mut h.sent)?;
    for (id, name) in [
        (12, MCP_DISPATCH_TOOL),
        (9, DIRECT),
        (12, MCP_DISPATCH_TOOL),
        (3, DIRECT),
    ] {
        h.send(callback(id, name))?;
    }
    h.drive()?;
    answers(&mut h.sent, [(3, None), (12, None)])?;
    let batch = client.callback_usage_for_sim();
    if effects.started.load(Ordering::SeqCst) != 3 || batch.0 == 0 {
        return Err("callback_batch: duplicate invoked or missing live bodies".into());
    }
    catalog(&h.replies, ORIGINAL)?;
    h.send(callback(12, MCP_DISPATCH_TOOL))?;
    h.drive()?;
    let mut ids = [80, request];
    ids.sort_unstable();
    resume(&mut h.sent, &ids)?;
    answers(&mut h.sent, [(12, None)])?;
    h.send(RemoteFrame::CallbackCancel { id: 9 })?;
    h.send(callback(9, DIRECT))?;
    h.drive()?;
    answers(&mut h.sent, [(9, Some(RETIRED))])?;
    if client.callback_usage_for_sim() != batch {
        return Err("callback_cancel: lost sibling or uncharged draining effect".into());
    }
    h.send(callback(3, DIRECT))?;
    h.drive()?;
    answers(&mut h.sent, [(3, None)])?;
    h.send(RemoteFrame::Update {
        id: request,
        update: json!({"call_id":"cell/code-3","name":DIRECT,"input":{"payload":3}}),
    })?;
    h.send(RemoteFrame::Update {
        id: request,
        update: json!({"completed":{"call_id":"cell/code-3","name":DIRECT,"input":{"payload":3},"output":"probe payload","metadata":null,"success":true,"started_after_ns":1,"duration_ns":3}}),
    })?;
    h.send(RemoteFrame::Reply {
        id: request,
        result: Ok(Some(
            json!({"cell":null,"output":"done","success":true,"nested_calls":[{"call_id":"cell/code-3","delivered":true}]}),
        )),
    })?;
    h.send(RemoteFrame::Reply {
        id: 80,
        result: Err("unidentified".into()),
    })?;
    h.send(callback(17, DIRECT))?;
    h.drive()?;
    answers(&mut h.sent, [(17, Some(RETIRED))])?;
    let std::task::Poll::Ready(Ok(value)) = poll(execute.as_mut()) else {
        return Err("callback cell did not settle after an unkeyed reply".into());
    };
    drop(execute);
    observer.check(&value, Some(("cell/code-3", DIRECT)))?;
    if !matches!(&value.output, ToolOutputBody::Text(text) if text == "done") {
        return Err("unkeyed reply erased the cell output".into());
    }
    effects.release.fire();
    h.drive()?;
    if h.sent.try_recv().is_ok()
        || effects.finished.load(Ordering::SeqCst) != 3
        || client.callback_usage_for_sim() != (0, 0)
    {
        return Err(
            "callback_cancel: late result escaped retirement or an effect did not drain once"
                .into(),
        );
    }
    for id in [3, 9, 12, 18] {
        h.send(callback(id, DIRECT))?;
    }
    h.drive()?;
    answers(&mut h.sent, [3, 9, 12, 18].map(|id| (id, Some(RETIRED))))?;
    if effects.started.load(Ordering::SeqCst) != 3 || client.callback_usage_for_sim() != (0, 0) {
        return Err("retired callback was adopted again".into());
    }
    catalog(&h.replies, REPLACEMENT)?;
    h.drive()?;
    resume(&mut h.sent, &[])?;
    let mut fresh = host.execute_with_local_tools("probe", ctx.as_context(), tools(), None);
    if poll(fresh.as_mut()).is_ready() {
        return Err("replacement origin did not open".into());
    }
    h.drive()?;
    super::dispatched(&mut h.sent)?;
    h.send(callback(2048, DIRECT))?;
    h.drive()?;
    answers(&mut h.sent, [(2048, None)])?;
    for id in 3..=1027 {
        h.send(callback(id, MCP_DISPATCH_TOOL))?;
    }
    h.drive()?;
    answers(
        &mut h.sent,
        (3..1027)
            .map(|id| (id, None))
            .chain([(1027, Some("callback budget exhausted; not invoked"))]),
    )?;
    if effects.started.load(Ordering::SeqCst) != 1028 {
        return Err(
            "callback_limit: refused callback ran or previous runtime fenced fresh ids".into(),
        );
    }
    h.send(callback(2048, MCP_DISPATCH_TOOL))?;
    h.send(callback(3, MCP_DISPATCH_TOOL))?;
    h.drive()?;
    answers(&mut h.sent, [(2048, Some(RETIRED)), (3, None)])?;
    if effects.started.load(Ordering::SeqCst) != 1028 {
        return Err("callback_limit: an evicted ID ran twice".into());
    }
    let replays = client.callback_usage_for_sim();
    h.send(RemoteFrame::CallbackCancel { id: 2048 })?;
    h.drive()?;
    if replays.0 == 0 || client.callback_usage_for_sim() != replays {
        return Err("callback_cancel: evicted ID disturbed live replays".into());
    }
    for id in 3..1027 {
        h.send(RemoteFrame::CallbackCancel { id })?;
    }
    h.drive()?;
    if client.callback_usage_for_sim() != (0, 0) {
        return Err("callback_cancel: evicted direct answer retained".into());
    }
    let window = nanocode_code_mode::remote::wire::CallbackWindow::default();
    let body = format!(
        r#"{{"type":"callback_result","id":1,"result":{{"Err":"{}"}}}}"#,
        "x".repeat(1 << 20)
    );
    let queued = vec![body.as_str(); 255];
    let charge = window.charge(&queued).map_err(|issue| issue.to_string())?;
    if window.charge(&[body.as_str()]).is_ok() {
        return Err("queued callback bytes exceeded the transport window".into());
    }
    drop(charge);
    window.charge(&queued).map_err(|issue| issue.to_string())?;
    drop(h.replies);
    if poll(h.driver.as_mut()).is_pending() || client.callback_usage_for_sim() != (0, 0) {
        return Err("terminal loss kept callback payloads".into());
    }
    Ok(())
}
