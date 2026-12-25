use super::*;

async fn overflowed(mock: &Arc<Mock>, round: &mut Round, items: &mut Vec<u64>) -> Checked<bool> {
    let mut live = Live(items);
    round
        .overflow(mock, &mut live, std::future::pending())
        .await
        .map_err(|error| format!("overflow: {error}"))
}

async fn boundary(
    mock: &Arc<Mock>,
    round: &mut Round,
    items: &mut Vec<u64>,
    load: ContextLoad,
) -> Checked<AtBoundary> {
    let mut live = Live(items);
    round
        .at_boundary(mock, &mut live, load, std::future::pending())
        .await
        .map_err(|error| format!("boundary: {error}"))
}

fn tickets(events: &mut AgentEvents) -> Checked<Vec<(String, String)>> {
    let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
    Ok(drained(events)?
        .into_iter()
        .filter(|(kind, _)| *kind == AgentEventKind::CompactionSettled)
        .map(|(_, payload)| (text(&payload["trigger"]), text(&payload["status"])))
        .collect())
}

fn named(tickets: &[(&str, &str)]) -> Vec<(String, String)> {
    tickets
        .iter()
        .map(|(trigger, status)| ((*trigger).to_owned(), (*status).to_owned()))
        .collect()
}

pub(super) async fn overflow_once() -> Checked {
    let (mock, mut events) = Mock::open(vec![1, 2, 3], true);
    mock.latency.set(Some(TICK));
    let mut items = mock.lend().await;
    let mut round = Round::default();
    let first = overflowed(&mock, &mut round, &mut items).await?;
    expect(first && items == [SUMMARY] && mock.paid() == 1, || {
        format!("a refused request left {items:?} (installed {first})")
    })?;
    let last = mock
        .engine()
        .last_installed()
        .ok_or("an overflow ticket installed without a receipt")?;
    expect(
        last.usage.reported().input_tokens() == PAID && last.usage.is_exact(),
        || format!("an overflow ticket reports {:?}", last.usage),
    )?;
    items.push(4);
    let second = overflowed(&mock, &mut round, &mut items).await?;
    expect(
        !second && items == [SUMMARY, 4] && mock.paid() == 1 && round.summarized(),
        || format!("one refused request was summarized {} times", mock.paid()),
    )?;
    round.accepted();
    let third = overflowed(&mock, &mut round, &mut items).await?;
    expect(third && items == [SUMMARY + 1] && mock.paid() == 2, || {
        format!("the request after an accepted one left {items:?} (installed {third})")
    })?;
    let settled = tickets(&mut events)?;
    let installed = named(&[("overflow", "installed"), ("overflow", "installed")]);
    expect(settled == installed, || {
        format!("two overflow tickets settled as {settled:?}")
    })
}

pub(super) async fn overflow_cancels_open() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let open = mock.begin().await?;
    sleep(TICK).await;
    mock.latency.set(Some(TICK));
    let mut items = mock.lend().await;
    let mut round = Round::default();
    let installed = overflowed(&mock, &mut round, &mut items).await?;
    settled(&open, "cancelled", false).await?;
    expect(installed && items == [SUMMARY + 1], || {
        format!("an overflow beside an open ticket left {items:?} (installed {installed})")
    })
}

pub(super) async fn overflow_stops() -> Checked {
    for dropped in [false, true] {
        let (mock, mut events) = Mock::open(vec![1, 2, 3], true);
        let mut items = mock.lend().await;
        let mut round = Round::default();
        let mut live = Live(&mut items);
        let ended = match dropped {
            true => {
                let waiting = round.overflow(&mock, &mut live, std::future::pending());
                nanocode_platform::timeout(TICK, waiting).await.ok()
            }
            false => {
                let stopped = round.overflow(&mock, &mut live, sleep(TICK));
                nanocode_platform::timeout(WAIT, stopped).await.ok()
            }
        };
        let expected = match dropped {
            true => ended.is_none(),
            false => matches!(ended, Some(Ok(false))),
        };
        expect(expected, || {
            format!("a stopped turn (dropped {dropped}) waited for its overflow summary")
        })?;
        sleep(WAIT).await;
        let settled = tickets(&mut events)?;
        expect(
            mock.compactor.open().is_none()
                && items == [1, 2, 3]
                && settled == named(&[("overflow", "cancelled")]),
            || {
                format!(
                    "the overflow ticket of a stopped turn (dropped {dropped}) settled as {settled:?}"
                )
            },
        )?;
    }
    Ok(())
}

pub(super) async fn overflow_stops_late() -> Checked {
    let (mock, mut events) = Mock::open(vec![1, 2, 3], true);
    mock.latency.set(Some(TICK));
    let mut items = mock.lend().await;
    let mut round = Round::default();
    let installed = round
        .overflow(&mock, &mut Live(&mut items), mock.summarized.wait())
        .await
        .map_err(|error| format!("overflow: {error}"))?;
    sleep(WAIT).await;
    let settled = tickets(&mut events)?;
    expect(
        !installed
            && mock.compactor.open().is_none()
            && items == [1, 2, 3]
            && settled == named(&[("overflow", "cancelled")]),
        || {
            format!(
                "the overflow ticket of a turn stopped as its summary completed left {items:?} (installed {installed}) and settled as {settled:?}"
            )
        },
    )
}

pub(super) async fn overflow_after_failed_summary() -> Checked {
    let (mock, mut events) = Mock::open(vec![1, 2, 3], true);
    mock.latency.set(Some(TICK));
    mock.provider_fails.set(true);
    let mut items = mock.lend().await;
    let mut round = Round::default();
    boundary(&mock, &mut round, &mut items, load(3, 100)).await?;
    sleep(WAIT).await;
    mock.provider_fails.set(false);
    let at = boundary(&mock, &mut round, &mut items, load(101, 100)).await?;
    let settled = tickets(&mut events)?;
    expect(
        at == AtBoundary::Installed
            && items == [SUMMARY + 1]
            && settled == named(&[("threshold", "failed"), ("overflow", "installed")]),
        || format!("an unfit request met {at:?} with {items:?} after {settled:?}"),
    )?;
    let again = boundary(&mock, &mut round, &mut items, load(101, 100)).await?;
    sleep(WAIT).await;
    expect(again == AtBoundary::Unchanged && mock.paid() == 2, || {
        format!(
            "a request that was summarized met its boundary as {again:?} after {} summaries",
            mock.paid()
        )
    })
}

pub(super) async fn overflow_empty_tail() -> Checked {
    for grown in [false, true] {
        let (mock, _events) = Mock::open(vec![1, 1, 1], false);
        mock.latency.set(Some(TICK));
        let mut items = mock.lend().await;
        let mut round = Round::default();
        boundary(&mock, &mut round, &mut items, load(3, 100)).await?;
        sleep(WAIT).await;
        if grown {
            items.push(1);
        }
        let unfit = ContextLoad {
            input: items.len() as u64,
            window: 0,
            trigger: Some(3),
        };
        let at = boundary(&mock, &mut round, &mut items, unfit).await?;
        let (paid, left) = match grown {
            true => (2, SUMMARY + 1),
            false => (1, SUMMARY),
        };
        expect(
            at == AtBoundary::Installed && items == [left] && mock.paid() == paid,
            || {
                format!(
                    "an install with a tail ({grown}) that left the request unfit left {items:?} after {} summaries",
                    mock.paid()
                )
            },
        )?;
        let refused = overflowed(&mock, &mut round, &mut items).await?;
        expect(!refused && mock.paid() == paid, || {
            format!(
                "a request refused after an install with a tail ({grown}) was summarized {} times",
                mock.paid()
            )
        })?;
    }
    Ok(())
}

pub(super) async fn overflow_failed_render() -> Checked {
    let (mock, mut events) = Mock::open(vec![1, 2, 3], true);
    let host = mock.host();
    host.fail(true);
    mock.latency.set(Some(TICK));
    let mut items = mock.lend().await;
    let mut round = Round::default();
    let installed = overflowed(&mock, &mut round, &mut items).await?;
    let settled = drained(&mut events)?
        .into_iter()
        .rfind(|(kind, _)| *kind == AgentEventKind::CompactionSettled)
        .map(|(_, payload)| payload)
        .ok_or("an overflow ticket settled without an event")?;
    let left = mock.compactor.instructions();
    expect(
        installed
            && items == [SUMMARY]
            && left.as_deref() == Some(OPENED)
            && settled["status"] == "installed"
            && settled["render_error"].is_string(),
        || {
            format!(
                "an overflow ticket whose render failed left {items:?} and {left:?} and settled as {settled}"
            )
        },
    )
}

pub(super) async fn overflow_transient() -> Checked {
    let (mock, mut events) = Mock::open(vec![1, 2, 3], true);
    mock.engine().never_compact();
    let mut items = mock.lend().await;
    let mut round = Round::default();
    let installed = overflowed(&mock, &mut round, &mut items).await?;
    let published = drained(&mut events)?.len();
    expect(
        !installed && items == [1, 2, 3] && mock.paid() == 0 && published == 0,
        || {
            format!(
                "a transient session met a refused request with {items:?} and {published} events"
            )
        },
    )
}
