use super::*;
use crate::mocks::{
    OverflowSeen as Seen, drain_turn_usage, expect_overflow as expect, settled_tickets as tickets,
};
use nanocode::TurnControl;
use nanocode_agent_core::compaction::InstructionsFor;
use nanocode_sync::{FutureExt as _, Slot};
use std::task::{Context, Wake, Waker};

async fn seen(
    session: &Session,
    stream: &mut AgentEvents,
    turn: Turn,
    from: usize,
) -> Result<Seen, String> {
    let answered = drain_turn_usage(turn, TOO_LARGE).await;
    nanocode_platform::sleep(SETTLED).await;
    Ok(Seen {
        tickets: tickets(stream),
        summaries: u64::try_from(session.wire.asked_summaries() - from).unwrap_or(u64::MAX),
        answered,
        installed: session.last_installed()?.is_some(),
    })
}

const TOO_LARGE: &str = "exceeded the model context window";

async fn refused_request(refusals: u64) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let mut stream = session.agent.subscribe();
    session.wire.overflows.store(refusals, Ordering::Release);
    let turn = session.prompt("mark-refused", "mark-refused").await?;
    let seen = seen(&session, &mut stream, turn, 0).await?;
    let expected = Seen {
        tickets: vec![("overflow".to_owned(), "installed".to_owned())],
        summaries: 1,
        answered: match refusals {
            1 => Ok(TURN_INPUT),
            _ => Err("too large"),
        },
        installed: true,
    };
    expect("a refused request", &seen, &expected)?;
    session.close().await
}

async fn unfit_request() -> Result<(), String> {
    let (session, mut stream) = threshold(Open {
        window: Some(WINDOW),
        ..Open::default()
    })
    .await?;
    session.wire.summary.set(SummaryReply::Refused);
    session.wire.input.store(TRIGGER, Ordering::Release);
    session.ask("mark-trigger").await?;
    session.wire.input.store(WINDOW, Ordering::Release);
    session.ask("mark-full").await?;
    nanocode_platform::sleep(SETTLED).await;
    let failed = tickets(&mut stream);
    if failed != [("threshold".to_owned(), "failed".to_owned())] {
        return Err(format!("a refused threshold summary settled as {failed:?}"));
    }
    session.wire.summary.set(SummaryReply::Compacted);
    session.wire.input.store(TURN_INPUT, Ordering::Release);
    let from = session.wire.asked_summaries();
    let turn = session.prompt("mark-unfit", "mark-unfit").await?;
    let seen = seen(&session, &mut stream, turn, from).await?;
    let expected = Seen {
        tickets: vec![("overflow".to_owned(), "installed".to_owned())],
        summaries: 1,
        answered: Ok(TURN_INPUT),
        installed: true,
    };
    expect("a request that does not fit", &seen, &expected)?;
    ordered(
        &session.wire.last_turn(),
        &["mark-full", "mark-unfit", SUMMARY],
        &["answer-"],
    )?;
    session.close().await
}

type Action = Box<dyn FnOnce() + Send>;

fn on_render(session: &Session) -> Result<Arc<Slot<Action>>, String> {
    let render = session.host.source();
    let at_render = Arc::new(Slot::<Action>::default());
    let action = Arc::clone(&at_render);
    session
        .agent
        .set_instructions_source(Arc::new(move |reason| {
            if matches!(reason, InstructionsFor::Install(_))
                && let Some(run) = action.take()
            {
                run();
            }
            render(reason)
        }))
        .map_err(failed("set instructions"))?;
    Ok(at_render)
}

async fn stopped_summary(late: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let mut stream = session.agent.subscribe();
    session.wire.overflows.store(1, Ordering::Release);
    let stop = on_render(&session)?;
    session.wire.hold_summary(0);
    let turn = session.prompt("mark-stopped", "mark-stopped").await?;
    until(|| session.wire.asked_summaries() == 1).await;
    match late {
        true => {
            let control = turn.control();
            stop.put(Box::new(move || crate::mocks::stop(control)));
            session.wire.release_summary();
        }
        false => turn.cancel().await.map_err(failed("cancel"))?,
    }
    let seen = seen(&session, &mut stream, turn, 0).await?;
    session.wire.release_summary();
    let expected = Seen {
        tickets: vec![("overflow".to_owned(), "cancelled".to_owned())],
        summaries: 1,
        answered: Err("cancelled"),
        installed: false,
    };
    let what = match late {
        true => "a turn stopped as its overflow summary completed",
        false => "a turn stopped during its overflow summary",
    };
    expect(what, &seen, &expected)?;
    session.ask(NEXT).await?;
    ordered(
        &session.wire.last_turn(),
        &["mark-old", "mark-cut", "mark-stopped", NEXT],
        &[SUMMARY],
    )?;
    session.close().await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stop {
    FirstWrite,
    BeforePrepare,
    BeforeClaim,
    Refill,
    OverflowWrite,
    Never,
}

struct Cancel(Slot<TurnControl>);

impl Wake for Cancel {
    fn wake(self: Arc<Self>) {
        if let Some(turn) = self.0.take() {
            crate::mocks::stop(turn);
        }
    }
}

fn cancel_on_reply(mut reply: Pin<&mut impl Future>, turn: TurnControl) {
    let waker = Waker::from(Arc::new(Cancel(Slot::new(Some(turn)))));
    assert!(
        reply
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending()
    );
}

async fn delayed_install(
    session: &Session,
    after_lookup: bool,
) -> Result<(CompactionTicket, nanocode_platform::HostFuture), String> {
    let render = Render::now(OPENED);
    let ticket = session.begin(Some(&render)).await?;
    let mut spawned = crate::host::spawned();
    let (mut worker, _) = spawned.pop().ok_or("no summary worker")?;
    if !spawned.is_empty() {
        return Err("unexpected work alongside the summary worker".to_owned());
    }
    nanocode_sync::select! {
        () = render.asked() => {}
        () = &mut worker => return Err("idle install ended before rendering".to_owned()),
    }
    if after_lookup {
        const COMMAND_CAPACITY: usize = 8;
        for _ in 0..COMMAND_CAPACITY {
            assert!(session.agent.context_budget().now_or_never().is_none());
        }
        assert!(worker.as_mut().now_or_never().is_none());
    }
    Ok((ticket, worker))
}

async fn two_tickets(stop: Stop) -> Result<(), String> {
    let session = Session::started(Open {
        window: Some(WINDOW),
        ..Open::default()
    })
    .await?;
    let mut stream = session.agent.subscribe();
    let after_lookup = matches!(stop, Stop::Never | Stop::OverflowWrite);
    let (first, mut worker) = delayed_install(&session, after_lookup).await?;
    let at_render = on_render(&session)?;
    let tail = "tail ".repeat(usize::try_from(WINDOW).map_err(failed("window"))?);
    if stop == Stop::BeforeClaim {
        session.wire.hold_summary(1);
    }
    let turn = session.prompt(&tail, "mark-tail").await?;
    if first.receipt().now_or_never().is_some() {
        return Err("the first cut settled before the tail turn could install it".to_owned());
    }
    let mut receipt = std::pin::pin!(first.receipt());
    let control = turn.control();
    let probe = Arc::new(Slot::default());
    match stop {
        Stop::FirstWrite => session.gates.on_cut(move || crate::mocks::stop(control)),
        Stop::BeforePrepare => cancel_on_reply(receipt.as_mut(), control),
        _ => {
            if stop == Stop::BeforeClaim {
                until(|| session.wire.asked_summaries() == 2).await;
                assert!(worker.as_mut().now_or_never().is_none());
                session
                    .agent
                    .context_budget()
                    .await
                    .map_err(failed("command while preparing"))?;
                session.wire.release_summary();
            }
            let agent = session.agent.clone();
            let gates = Arc::clone(&session.gates);
            let pending = Arc::clone(&probe);
            at_render.put(Box::new(move || {
                let resume = move || {
                    assert!(worker.as_mut().now_or_never().is_none());
                    nanocode_platform::spawn(worker);
                };
                if stop == Stop::OverflowWrite {
                    gates.on_cut(move || {
                        resume();
                        crate::mocks::stop(control);
                    });
                    return;
                }
                resume();
                match stop {
                    Stop::BeforeClaim => {
                        assert!(agent.context_budget().now_or_never().is_none());
                        crate::mocks::stop(control);
                    }
                    Stop::Refill => {
                        let mut reply = Box::pin(async move { agent.context_budget().await });
                        cancel_on_reply(reply.as_mut(), control);
                        pending.put(reply);
                    }
                    _ => {}
                }
            }));
        }
    }
    let answer = within("turn after a cut", drain_turn_usage(turn, TOO_LARGE)).await?;
    if let Some(reply) = probe.take() {
        reply.await.map_err(failed("refilled command"))?;
    }
    let receipt = receipt.await;
    check_cuts(&session, &mut stream, &receipt, stop, answer).await?;
    session.close().await
}

async fn check_cuts(
    session: &Session,
    stream: &mut AgentEvents,
    receipt: &CompactionReceipt,
    stop: Stop,
    answer: Result<u64, &'static str>,
) -> Result<(), String> {
    if installed(receipt)? == 0
        || receipt
            .installed()
            .is_none_or(|cut| cut.input_tokens <= WINDOW)
    {
        return Err("the first cut did not leave a nonempty over-window tail".to_owned());
    }
    if let Some(open) = session
        .agent
        .open_compaction()
        .map_err(failed("open ticket"))?
    {
        within("overflow receipt", open.receipt()).await?;
    }
    let mut expected = vec![("host".to_owned(), "installed".to_owned())];
    let kept = matches!(
        stop,
        Stop::FirstWrite | Stop::BeforePrepare | Stop::BeforeClaim
    );
    if stop != Stop::FirstWrite {
        let status = if kept { "cancelled" } else { "installed" };
        expected.push(("overflow".to_owned(), status.to_owned()));
    }
    let ended = tickets(stream);
    let result = if stop == Stop::Never {
        Ok(TURN_INPUT)
    } else {
        Err("cancelled")
    };
    let last = session.last_installed()?.ok_or("no installed cut")?.0;
    let first_retained = last == receipt.id.as_str();
    if ended != expected || answer != result || first_retained != kept {
        return Err(format!(
            "turn ended {answer:?}, tickets {ended:?}, first cut retained: {first_retained}"
        ));
    }
    Ok(())
}

async fn crashed_summary(refused: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.overflows.store(1, Ordering::Release);
    session.wire.hold_summary(0);
    let turn = session.prompt("mark-crashed", "mark-crashed").await?;
    until(|| session.wire.asked_summaries() == 1).await;
    session.flushed().await?;
    let crashed = session.copied().await?;
    if crashed.last_installed()?.is_some() {
        return Err("a summary that did not install is reported as installed".to_owned());
    }
    let from = crashed.wire.asked_summaries();
    crashed
        .wire
        .overflows
        .store(u64::from(refused), Ordering::Release);
    crashed.ask("mark-crashed").await?;
    let paid = crashed.wire.asked_summaries() - from;
    if paid != usize::from(refused) {
        return Err(format!(
            "a turn resumed after a crash in its summary asked for {paid} summaries"
        ));
    }
    if refused {
        ordered(
            &crashed.wire.last_turn(),
            &["mark-cut", "mark-crashed", SUMMARY],
            &[],
        )?;
    }
    crashed.close().await?;
    session.wire.release_summary();
    turn.result().await.map_err(failed("live turn"))?;
    session.close().await
}

const PIXEL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

fn pictured(text: &str) -> nanocode_agent_core::input::Prompt {
    let mut prompt = nanocode_agent_core::input::Prompt::new("");
    prompt.instruction = nanocode_agent_core::input::PromptInput::Content(vec![
        nanocode_agent_core::input::UserInput::Text {
            text: text.to_owned(),
        },
        nanocode_agent_core::input::UserInput::Image {
            image_url: PIXEL.to_owned(),
            detail: None,
        },
    ]);
    prompt
}

async fn rejected_image() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let mut stream = session.agent.subscribe();
    session.wire.summary.set(SummaryReply::RejectsImages);
    session.wire.overflows.store(1, Ordering::Release);
    let turn = session
        .agent
        .prompt(PromptRequest::new(pictured("mark-image")).request_id("mark-image"))
        .await
        .map_err(failed("mark-image"))?;
    let seen = seen(&session, &mut stream, turn, 0).await?;
    let expected = Seen {
        tickets: vec![("overflow".to_owned(), "installed".to_owned())],
        summaries: 2,
        answered: Ok(TURN_INPUT),
        installed: true,
    };
    expect(
        "a refused request whose summary rejects an image",
        &seen,
        &expected,
    )?;
    session.close().await
}

pub(super) const CASES: &[Case] = &[
    ("overflow: stop during the first cut", || {
        Box::pin(two_tickets(Stop::FirstWrite))
    }),
    ("overflow: stop before the second prepare", || {
        Box::pin(two_tickets(Stop::BeforePrepare))
    }),
    ("overflow: stop in the install backlog", || {
        Box::pin(two_tickets(Stop::BeforeClaim))
    }),
    ("overflow: stop after the backlog cutoff", || {
        Box::pin(two_tickets(Stop::Refill))
    }),
    ("overflow: stop during the second cut", || {
        Box::pin(two_tickets(Stop::OverflowWrite))
    }),
    ("overflow: late idle request", || {
        Box::pin(two_tickets(Stop::Never))
    }),
    ("overflow: a refused request", || {
        Box::pin(refused_request(1))
    }),
    ("overflow: a request refused twice", || {
        Box::pin(refused_request(2))
    }),
    ("overflow: a request that does not fit", || {
        Box::pin(unfit_request())
    }),
    ("overflow: stopped during the summary", || {
        Box::pin(stopped_summary(false))
    }),
    ("overflow: stopped as the summary completes", || {
        Box::pin(stopped_summary(true))
    }),
    ("overflow: resumed after a crash in the summary", || {
        Box::pin(crashed_summary(false))
    }),
    (
        "overflow: refused again after a crash in the summary",
        || Box::pin(crashed_summary(true)),
    ),
    ("overflow: a summary that rejects an image", || {
        Box::pin(rejected_image())
    }),
];
