use super::*;
use nanocode::ServiceTier;

struct TierSender(Arc<Wire>);

impl nanocode_http::layer::Sender for TierSender {
    fn send(
        &self,
        request: nanocode_http::layer::Request,
    ) -> nanocode_http::layer::BoxFuture<
        '_,
        Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
    > {
        Box::pin(async move {
            let body = request.body.collect().await?;
            self.0
                .bodies
                .update(|bodies| bodies.push(String::from_utf8_lossy(&body).into_owned()));
            let mut response = model_response(vec![json!({"text": DONE})], true);
            if self.0.bodies.get().len() == 3 {
                response.headers.insert(
                    "x-gemini-service-tier",
                    nanocode_http::header::HeaderValue::from_static("standard"),
                );
            }
            Ok(response)
        })
    }
}

async fn run(wire: &Arc<Wire>, media: &Media, store: Store) -> Result<(), String> {
    for (index, (tier, expected, amount)) in [
        (None, None, 18_000),
        (Some(ServiceTier::Priority), Some("priority"), 32_400),
        (None, Some("priority"), 18_000),
        (Some(ServiceTier::Standard), None, 18_000),
        (None, None, 18_000),
        (Some(ServiceTier::Fast), Some("priority"), 32_400),
    ]
    .into_iter()
    .enumerate()
    {
        let (session, facts) = media.open(store).await?;
        let rt = runtime(
            Arc::new(TierSender(Arc::clone(wire))),
            session,
            facts,
            tools(wire, None),
            true,
        )?;
        let (agent, mut events) = if index == 0 {
            rt.spawn().session_id(SESSION).build().await
        } else {
            rt.open_session(SESSION).await
        }
        .map_err(|e| format!("tier open {index}: {e}"))?;
        if let Some(tier) = tier {
            agent
                .set_service_tier(tier)
                .await
                .map_err(|e| format!("set {tier:?}: {e}"))?;
        }
        let done = agent
            .prompt(PromptRequest::new(PROMPT).request_id(format!("tier-{index}")))
            .await
            .map_err(|e| format!("tier admit: {e}"))?
            .result()
            .await
            .map_err(|e| format!("tier turn: {e}"))?;
        let bodies = wire.bodies.get();
        let body: Value = serde_json::from_str(bodies.get(index).ok_or("missing tier request")?)
            .map_err(|e| e.to_string())?;
        if body.get("serviceTier") != expected.map(Value::from).as_ref()
            || body["generationConfig"].get("serviceTier").is_some()
        {
            return Err(format!(
                "antigravity_priority_omitted: request {index} sent {:?}, expected {expected:?}",
                body.get("serviceTier")
            ));
        }
        let cost = done
            .usage()
            .and_then(nanocode::TurnUsage::estimated_cost)
            .ok_or("missing tier cost")?;
        let nanocode_types_core::pricing::CostTier::Single(served) = cost.service_tier() else {
            return Err(format!("single call {index} reported mixed tiers"));
        };
        crate::cross_provider_parity::check_billing(&mut events, done.usage(), 1, served)?;
        if cost.amount().nano_usd() != amount {
            return Err(format!(
                "tier request {index} cost {cost:?}, expected {amount} nano USD"
            ));
        }
        agent.shutdown().await.map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub(super) fn simulate(seed: u64, stats: &mut AntigravityStats, digest: &mut u64) -> Vec<String> {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut wrong = Vec::new();
    if !AntigravityHarness::selection(MODEL).supports_fast_mode()
        || AntigravityHarness::selection("gemini-4-carbon").supports_fast_mode()
    {
        wrong.push("Gemini fast mode must be scoped to Neon".to_owned());
    }
    let tokens = nanocode::GeminiTokens {
        input_tokens: 10,
        cached_input_tokens: 4,
        output_tokens: 2,
    };
    let priority = nanocode::GeminiTokens {
        input_tokens: 5,
        cached_input_tokens: 2,
        output_tokens: 1,
    };
    if tokens
        .estimate_with_priority(MODEL, priority)
        .map(|cost| cost.amount().nano_usd())
        != Some(68_040)
    {
        wrong.push("mixed Standard and Priority calls used the wrong Neon rates".to_owned());
    }
    for store in [Store::Kv, Store::GateLog] {
        let media = media(seed, &clock);
        let wire = Arc::new(Wire::default());
        match epoch(
            seed,
            &clock,
            "antigravity priority",
            run(&wire, &media, store),
        ) {
            (Ended::Finished, Some(Ok(()))) => {}
            (_, Some(Err(error))) => wrong.push(format!("{store:?}: {error}")),
            (ended, _) => wrong.push(format!("priority {store:?} ended {ended:?}")),
        }
        stats.cases += 1;
        stats.epochs += 1;
        let calls = wire.bodies.get().len() as u64;
        stats.model_calls += calls;
        *digest = fnv(*digest, &calls.to_le_bytes());
    }
    wrong
}
