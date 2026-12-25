use super::*;
use crate::mocks::{
    OverflowSeen as Seen, drain_turn_usage, expect_overflow as expect, settled_tickets as tickets,
};

const TOO_LARGE: &str = "exceeded the context window";
const WINDOW: u64 = 2 * TRIGGER;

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

async fn refused_request(refusals: u64) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let mut stream = session.agent.subscribe();
    session.wire.overflows.store(refusals, Ordering::Release);
    let turn = session.prompt("mark-refused", "mark-refused").await?;
    let seen = seen(&session, &mut stream, turn, 0).await?;
    let expected = Seen {
        tickets: vec![("overflow".to_owned(), "installed".to_owned())],
        summaries: 2,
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
    let session = Session::fresh(Wire::new(false), Some(WINDOW)).await?;
    let mut stream = threshold(&session).await?;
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
    session.wire.summary.set(SummaryReply::Text);
    session.wire.input.store(TURN_INPUT, Ordering::Release);
    let from = session.wire.asked_summaries();
    let turn = session.prompt("mark-unfit", "mark-unfit").await?;
    let seen = seen(&session, &mut stream, turn, from).await?;
    let expected = Seen {
        tickets: vec![("overflow".to_owned(), "installed".to_owned())],
        summaries: 2,
        answered: Ok(TURN_INPUT),
        installed: true,
    };
    expect("a request that does not fit", &seen, &expected)?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &["mark-unfit"],
        &["mark-old", "mark-edge"],
    )?;
    session.close().await
}

async fn stopped_summary(late: bool) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let mut stream = session.agent.subscribe();
    session.wire.overflows.store(1, Ordering::Release);
    let held = usize::from(late);
    session.wire.hold_summary(held);
    let turn = session.prompt("mark-stopped", "mark-stopped").await?;
    until(|| session.wire.asked_summaries() > held).await;
    match late {
        true => {
            session.wire.stop.put(turn.control());
            session.wire.release_summary();
        }
        false => turn.cancel().await.map_err(failed("cancel"))?,
    }
    let seen = seen(&session, &mut stream, turn, 0).await?;
    session.wire.release_summary();
    let expected = Seen {
        tickets: vec![("overflow".to_owned(), "cancelled".to_owned())],
        summaries: u64::from(late) + 1,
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
        &session.wire.conversation(&session.wire.last_turn()),
        &["mark-old", "mark-edge", "mark-stopped", NEXT],
        &[SUMMARY],
    )?;
    session.close().await
}

async fn crashed_summary(refused: bool) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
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
    if paid != usize::from(refused) * 2 {
        return Err(format!(
            "a turn resumed after a crash in its summary asked for {paid} summaries"
        ));
    }
    if refused {
        ordered(
            &crashed.wire.conversation(&crashed.wire.last_turn()),
            &["mark-crashed"],
            &[],
        )?;
    }
    crashed.close().await?;
    session.wire.release_summary();
    turn.result().await.map_err(failed("live turn"))?;
    session.close().await
}

pub(super) const CASES: &[Case] = &[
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
];
