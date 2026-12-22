pub(super) mod callbacks;

use std::{
    pin::{Pin, pin},
    task::{Context, Poll, Waker},
};

use nanocode_code_mode::{
    embedded::{CodeModeHostError, HostFuture},
    remote::{
        HAND_RESTARTED, RemoteClient, RemoteContext, RemoteDelivery, RemoteFrame, RemoteLink,
        RemoteOperation, RemoteTransport,
    },
};
use nanocode_sync::{Slot, mpsc};
use serde_json::{Value, json};

const ORIGINAL: &str = "original";
const REPLACEMENT: &str = "replacement";

struct Link {
    requests: mpsc::UnboundedSender<RemoteFrame>,
    replies: Slot<mpsc::UnboundedReceiver<RemoteFrame>>,
    closes_on_restart: bool,
    gate: Option<std::sync::Arc<nanocode_sync::Signal>>,
}

impl RemoteLink for Link {
    fn resumes(&self) -> Option<String> {
        Some(ORIGINAL.to_owned())
    }

    fn send(
        &self,
        frames: Vec<RemoteFrame>,
        _: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            for frame in frames {
                if let Some(gate) = &self.gate
                    && matches!(frame, RemoteFrame::CallbackResult { .. })
                {
                    gate.wait().await;
                }
                self.requests
                    .send(frame)
                    .map_err(|_| CodeModeHostError::new("request receiver closed"))?;
            }
            Ok(())
        })
    }

    fn receive(&self) -> HostFuture<'_, Result<Vec<RemoteFrame>, CodeModeHostError>> {
        Box::pin(async {
            let mut replies = self
                .replies
                .take()
                .ok_or_else(|| CodeModeHostError::new("reply receiver already taken"))?;
            let frame = replies.recv().await;
            let mut batch = Vec::new();
            while let Ok(next) = replies.try_recv() {
                batch.push(next);
            }
            self.replies.put(replies);
            match frame {
                Some(RemoteFrame::Catalog { ref runtime_id, .. })
                    if self.closes_on_restart && runtime_id.as_deref() == Some(REPLACEMENT) =>
                {
                    Err(CodeModeHostError::new(HAND_RESTARTED))
                }
                Some(frame) => {
                    batch.insert(0, frame);
                    Ok(batch)
                }
                None => Err(CodeModeHostError::new("reply sender closed")),
            }
        })
    }

    fn close<'a>(&'a self, _: &'a str) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }
}

fn catalog(replies: &mpsc::UnboundedSender<RemoteFrame>, runtime: &str) -> Result<(), String> {
    let frame = serde_json::from_value(json!({
        "type": "catalog", "definitions": [], "runtime_id": runtime, "resumable": true,
    }))
    .map_err(|error| error.to_string())?;
    replies.send(frame).map_err(|error| error.to_string())
}

fn request(call_id: &str) -> RemoteOperation {
    RemoteOperation::Call {
        name: "probe".to_owned(),
        input: Value::Null,
        context: RemoteContext::new(
            "same-session".to_owned(),
            call_id.to_owned(),
            Some("same-turn".to_owned()),
        ),
        selected_tools: None,
        run_time_ms: None,
    }
}

fn poll<T>(future: Pin<&mut (impl Future<Output = T> + ?Sized)>) -> Poll<T> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

fn dispatched(requests: &mut mpsc::UnboundedReceiver<RemoteFrame>) -> Result<u64, String> {
    match requests.try_recv() {
        Ok(RemoteFrame::Request {
            id,
            resumable: true,
            ..
        }) => Ok(id),
        _ => Err("call did not reach the resumable runtime".to_owned()),
    }
}

fn resume(
    requests: &mut mpsc::UnboundedReceiver<RemoteFrame>,
    expected: &[u64],
) -> Result<(), String> {
    match requests.try_recv() {
        Ok(RemoteFrame::Resume { pending }) if pending == expected => Ok(()),
        _ => Err("resume did not name exactly the active runtime's requests".to_owned()),
    }
}

pub(super) fn run(closes_on_restart: bool) -> Result<(), String> {
    let (requests_tx, mut requests) = mpsc::unbounded_channel();
    let (replies, replies_rx) = mpsc::unbounded_channel();
    let (client, mut driver) = RemoteClient::new(
        Link {
            requests: requests_tx,
            replies: Slot::new(Some(replies_rx)),
            closes_on_restart,
            gate: None,
        },
        None,
    );
    let mut old = pin!(client.call(request("old")));
    assert!(poll(old.as_mut()).is_pending());
    assert!(poll(driver.as_mut()).is_pending());
    resume(&mut requests, &[])?;
    let old_id = dispatched(&mut requests)?;
    catalog(&replies, ORIGINAL)?;
    assert!(poll(driver.as_mut()).is_pending());
    resume(&mut requests, &[old_id])?;
    assert!(poll(old.as_mut()).is_pending());

    let mut queued = pin!(client.call(request("queued")));
    assert!(poll(queued.as_mut()).is_pending());
    catalog(&replies, REPLACEMENT)?;
    let _ = poll(driver.as_mut());
    if !matches!(poll(old.as_mut()), Poll::Ready(Err(issue)) if issue.message().contains(HAND_RESTARTED) && !issue.is_unsent())
    {
        return Err(
            "dispatched call did not fail with an unknown outcome on replacement".to_owned(),
        );
    }
    let mut fresh = pin!(client.call(request("fresh")));
    if let Poll::Ready(Err(issue)) = poll(fresh.as_mut()) {
        return Err(format!("new call failed after the hand restarted: {issue}"));
    }
    if !matches!(poll(queued.as_mut()), Poll::Ready(Err(issue)) if issue.is_unsent()) {
        return Err("call queued at restart was not reported as unsent".to_owned());
    }
    if !poll(driver.as_mut()).is_pending() {
        return Err("hand restart stopped the driver".to_owned());
    }
    resume(&mut requests, &[])?;
    let fresh_id = dispatched(&mut requests)?;
    if fresh_id == old_id || requests.try_recv().is_ok() {
        return Err("replacement received an old request again".to_owned());
    }

    catalog(&replies, REPLACEMENT)?;
    assert!(poll(driver.as_mut()).is_pending());
    resume(&mut requests, &[fresh_id])?;
    replies
        .send(RemoteFrame::Reply {
            id: fresh_id,
            result: Ok(Some(json!("replacement"))),
        })
        .map_err(|error| error.to_string())?;
    assert!(poll(driver.as_mut()).is_pending());
    if !matches!(poll(fresh.as_mut()), Poll::Ready(Ok(value)) if value == "replacement") {
        return Err("new call did not return the replacement runtime's reply".to_owned());
    }
    Ok(())
}
