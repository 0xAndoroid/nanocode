use super::*;
use crate::mocks::{OverflowSeen as Seen, expect_overflow as expect, overflow_class};

const WINDOW: u64 = 200_000;
const OVER_WINDOW: u64 = 250_000;

fn tickets(session: &mut Session) -> Checked<Vec<(String, String)>> {
    let text = |event: &Value, name: &str| event[name].as_str().unwrap_or_default().to_owned();
    Ok(session
        .seen()?
        .iter()
        .filter(|event| event.get("status").is_some())
        .map(|event| (text(event, "trigger"), text(event, "status")))
        .collect())
}

async fn seen(
    session: &mut Session,
    wire: &Wire,
    mut turn: nanocode::Turn,
    from: u64,
) -> Checked<Seen> {
    while nanocode_sync::StreamExt::next(&mut turn).await.is_some() {}
    let answered = match turn.result().await {
        Ok(result) => Ok(spent(&result)),
        Err(error) => Err(overflow_class(&error, TOO_LONG)),
    };
    sleep(REST).await;
    Ok(Seen {
        tickets: tickets(session)?,
        summaries: wire.paid.load(Ordering::SeqCst) - from,
        answered,
        installed: session
            .agent
            .last_compaction()
            .map_err(|error| format!("last compaction: {error}"))?
            .is_some(),
    })
}

const fn limited(window: u64) -> Options {
    Options {
        window: Some(window),
        ..sonnet()
    }
}

pub(super) fn refused_request(seed: u64) -> Checked<u64> {
    run(seed, "overflow refused request".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            let turn = session.begun("p1", HUGE).await?;
            let seen = seen(&mut session, &wire, turn, 0).await?;
            let expected = Seen {
                tickets: vec![("overflow".to_owned(), "installed".to_owned())],
                summaries: 1,
                answered: Ok(100),
                installed: true,
            };
            expect("a refused request", &seen, &expected)?;
            let sent = wire.last(false)?;
            require(marks(&sent) == ["sum"], || {
                format!(
                    "the request after the overflow summary holds {:?}",
                    marks(&sent)
                )
            })?;
            session.close().await?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

pub(super) fn exhausted_response(seed: u64) -> Checked<u64> {
    run(seed, "overflow exhausted response".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            let turn = session.begun("p1", EXHAUST).await?;
            let seen = seen(&mut session, &wire, turn, 0).await?;
            let expected = Seen {
                tickets: vec![("overflow".to_owned(), "installed".to_owned())],
                summaries: 1,
                answered: Ok(200),
                installed: true,
            };
            expect("a response that exhausted the window", &seen, &expected)?;
            let sent = wire.last(false)?;
            require(
                marks(&sent) == ["sum", "cut"] && sent.contains("Continue the current task"),
                || {
                    format!(
                        "the request after an exhausted response holds {:?}",
                        marks(&sent)
                    )
                },
            )?;
            session.close().await?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

pub(super) fn exhausted_again(seed: u64) -> Checked<u64> {
    run(seed, "overflow exhausted again".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            wire.exhausts.store(6, Ordering::SeqCst);
            let turn = session.begun("p1", "").await?;
            let seen = seen(&mut session, &wire, turn, 0).await?;
            let expected = Seen {
                tickets: vec![("overflow".to_owned(), "installed".to_owned())],
                summaries: 1,
                answered: Err("another error"),
                installed: true,
            };
            expect(
                "a response that exhausted the window again after its summary",
                &seen,
                &expected,
            )?;
            wire.exhausts.store(0, Ordering::SeqCst);
            session.turn("p2", "").await?;
            session.close().await?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

pub(super) fn unfit_request(seed: u64) -> Checked<u64> {
    run(seed, "overflow unfit request".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, limited(WINDOW), true).await?;
            session
                .agent
                .set_auto_compact_token_limit(Some(TRIGGER))
                .await
                .map_err(|error| format!("trigger: {error}"))?;
            wire.answer.set(Answer::Broken);
            session.turn("p0", &format!("{SIZE}{OVER_TRIGGER}")).await?;
            session.turn("p1", &format!("{SIZE}{OVER_WINDOW}")).await?;
            sleep(REST).await;
            let failed = tickets(&mut session)?;
            require(
                failed == [("threshold".to_owned(), "failed".to_owned())],
                || format!("a broken threshold summary settled as {failed:?}"),
            )?;
            wire.answer.set(Answer::Good);
            let from = wire.paid.load(Ordering::SeqCst);
            let turn = session.begun("p2", "").await?;
            let seen = seen(&mut session, &wire, turn, from).await?;
            let expected = Seen {
                tickets: vec![("overflow".to_owned(), "installed".to_owned())],
                summaries: 1,
                answered: Ok(100),
                installed: true,
            };
            expect("a request that does not fit", &seen, &expected)?;
            session.close().await?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

pub(super) fn over_after_install(seed: u64) -> Checked<u64> {
    run(seed, "overflow after an install".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, limited(TINY_WINDOW), true).await?;
            session.turn("p0", "").await?;
            let turn = session.begun("p1", "").await?;
            let seen = seen(&mut session, &wire, turn, 0).await?;
            let expected = Seen {
                tickets: vec![("threshold".to_owned(), "installed".to_owned())],
                summaries: 1,
                answered: Ok(100),
                installed: true,
            };
            expect(
                "a request over the window after an install that kept nothing",
                &seen,
                &expected,
            )?;
            session.close().await?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

pub(super) fn stopped_summary(seed: u64, late: bool) -> Checked<u64> {
    let label = match late {
        true => "overflow summary stopped late",
        false => "overflow stopped summary",
    };
    run(seed, label.to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            wire.summary.close();
            let turn = session.begun("p1", HUGE).await?;
            while wire.sent(true).is_empty() {
                sleep(Duration::from_millis(5)).await;
            }
            match late {
                true => {
                    wire.stop.put(turn.control());
                    wire.summary.open();
                }
                false => turn
                    .cancel()
                    .await
                    .map_err(|error| format!("cancel: {error}"))?,
            }
            let seen = seen(&mut session, &wire, turn, 0).await?;
            wire.summary.open();
            let expected = Seen {
                tickets: vec![("overflow".to_owned(), "cancelled".to_owned())],
                summaries: u64::from(late),
                answered: Err("cancelled"),
                installed: false,
            };
            let what = match late {
                true => "a turn stopped as its overflow summary completed",
                false => "a turn stopped during its overflow summary",
            };
            expect(what, &seen, &expected)?;
            let from = wire.sent(false).len();
            session.turn("p2", "").await?;
            let sent = wire.sent(false);
            let next = sent.get(from).ok_or("the next turn sent no request")?;
            let held = marks(next)
                .into_iter()
                .filter(|mark| mark.starts_with('p'))
                .collect::<Vec<_>>();
            require(held == ["p0", "p1", "p2"], || {
                format!("the turn after a stopped overflow summary holds {held:?}")
            })?;
            session.close().await?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

async fn cancelled(turn: nanocode::Turn) -> Checked {
    turn.cancel()
        .await
        .map_err(|error| format!("cancel: {error}"))?;
    let ended = turn.result().await;
    require(matches!(ended, Err(NanocodeError::TurnCancelled)), || {
        format!("a cancelled turn ended as {:?}", ended.map(|_| "completed"))
    })
}

async fn leaves_unread_image(session: &Session, wire: &Wire, id: &str) -> Checked {
    wire.images.store(true, Ordering::Release);
    wire.tools.close();
    let turn = session.begun(id, &format!("{TOOLS}1")).await?;
    sleep(REST).await;
    wire.hangs.store(true, Ordering::Release);
    wire.tools.open();
    sleep(REST).await;
    cancelled(turn).await?;
    wire.hangs.store(false, Ordering::Release);
    wire.images.store(false, Ordering::Release);
    let sent = wire.last(false)?;
    require(sent.contains("\"type\":\"image\""), || {
        "the cancelled request holds no tool image".to_owned()
    })
}

fn rewinds_to(run: &Run, medium: &Medium, turn: &str, expected: &[&str]) -> Checked {
    let gates = medium.gates()?;
    let dropped = run.act("rewind", async {
        rewound(gates, turn)
            .await
            .map_err(|error| format!("rewind to {turn}: {error:?}"))
    })?;
    require(dropped == expected, || {
        format!("a rewind to {turn} dropped {dropped:?}, not {expected:?}")
    })
}

fn settled_as(session: &mut Session, expected: [(&str, &str); 2]) -> Checked {
    let settled = tickets(session)?;
    let same = settled
        .iter()
        .map(|(trigger, status)| (trigger.as_str(), status.as_str()))
        .eq(expected);
    require(same, || {
        format!("the compactions settled as {settled:?}, not {expected:?}")
    })
}

pub(super) fn kept_after_cancelled_ticket(seed: u64) -> Checked<u64> {
    run(seed, "overflow after a wider ticket".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            leaves_unread_image(&session, &wire, "p1").await?;
            wire.too_long.store(1, Ordering::SeqCst);
            let turn = session.begun("p2", SLOW).await?;
            sleep(REST).await;
            session.compact().await?;
            turn.result()
                .await
                .map_err(|error| format!("turn p2: {error}"))?;
            settled_as(
                &mut session,
                [("host", "cancelled"), ("overflow", "installed")],
            )?;
            session.close().await
        })?;
        rewinds_to(run, &medium, "p2", &["p2"])?;
        Ok(wire.calls.get().len() as u64)
    })
}

pub(super) fn kept_twice(seed: u64) -> Checked<u64> {
    run(seed, "overflow keeps a turn twice".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            leaves_unread_image(&session, &wire, "p1").await?;
            wire.too_long.store(1, Ordering::SeqCst);
            let turn = session.begun("p2", SLOW).await?;
            sleep(SLOWED + REST).await;
            cancelled(turn).await?;
            wire.too_long.store(1, Ordering::SeqCst);
            session.turn("p3", "").await?;
            settled_as(
                &mut session,
                [("overflow", "installed"), ("overflow", "installed")],
            )?;
            session.close().await
        })?;
        rewinds_to(run, &medium, "p2", &["p2", "p3"])?;
        Ok(wire.calls.get().len() as u64)
    })
}
