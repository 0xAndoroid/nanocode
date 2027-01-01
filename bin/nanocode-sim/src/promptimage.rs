use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, ClaudeModel, Nanocode, PromptRequest, PromptRoute, SteerReceiptStatus, Tools,
    backend::Prompt,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
};
use nanocode_agent_core::input::UserInput;
use nanocode_sync::Atom;
use nanocode_sys::base64::STANDARD;
use nanocode_tool_host::{
    effects::EffectClass,
    image::{Image, Pixels, encode_png},
};
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    rng::Rng,
    steercarry::{CRASH_AFTER, epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4103";
const ROUTED_SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4104";
const STEER_SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4105";
const EXACT_SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4106";
const RESUME_STEER_SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4107";
const COLD_ROUTE_SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4108";
const SONNET_SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4109";
const REFUSED_SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4110";
const REFUSED_BYTES_SESSION: &str = "0190f5a2-7c1e-7000-8000-0000007a4111";
const CLAUDE_MODEL: &str = "claude-opus-5-5";
const BASE_URL: &str = "http://model.sim/v1";
const LIMIT_BYTES: usize = 5 * 1024 * 1024;
const POLL: Duration = Duration::from_millis(5);

struct Wire {
    hang: AtomicBool,
    hold: AtomicBool,
    entered: AtomicBool,
    released: AtomicBool,
    calls: AtomicU64,
    bodies: Atom<Vec<String>>,
}

impl Wire {
    fn new(hang: bool, hold: bool) -> Arc<Self> {
        Arc::new(Self {
            hang: AtomicBool::new(hang),
            hold: AtomicBool::new(hold),
            entered: AtomicBool::new(false),
            released: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            bodies: Atom::new(Vec::new()),
        })
    }

    fn reset_hold(&self, hold: bool) {
        self.hold.store(hold, Ordering::Release);
        self.entered.store(false, Ordering::Release);
        self.released.store(false, Ordering::Release);
    }
}

struct ClaudeWire(Arc<Wire>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let number = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            let body = request.body.clone();
            self.0.bodies.update(|bodies| bodies.push(body.clone()));
            drop(request);
            self.0.entered.store(true, Ordering::Release);
            if self.0.hang.load(Ordering::Acquire) {
                nanocode_platform::sleep(CRASH_AFTER * 2).await;
            }
            if self.0.hold.swap(false, Ordering::AcqRel) {
                while !self.0.released.load(Ordering::Acquire) {
                    nanocode_platform::sleep(POLL).await;
                }
            }
            let sse = crate::server::events(
                CLAUDE_MODEL,
                &format!("pi{number}"),
                &json!({"type": "text", "text": ""}),
                Some(json!({"type": "text_delta", "text": format!("reply {number}")})),
                "end_turn",
            );
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

fn oversized(rng: &mut Rng) -> String {
    let side = 1400 + u32::try_from(rng.below(200)).expect("a small side");
    let mut pixels = Vec::new();
    while pixels.len() < side as usize * side as usize * 3 {
        pixels.extend_from_slice(&rng.range(0, u64::MAX - 1).to_le_bytes());
    }
    pixels.truncate(side as usize * side as usize * 3);
    let image = Image::new(side, side, Pixels::Rgb8(pixels)).expect("the pixels fill the image");
    let png = encode_png(&image);
    assert!(png.len() > LIMIT_BYTES, "noise does not compress");
    format!("data:image/png;base64,{}", STANDARD.encode(png))
}

struct NoEffects;

impl nanocode_gates::Tools for NoEffects {
    fn effect(&self, _tool: &str) -> EffectClass {
        EffectClass::External
    }
}

fn facts(gates: &Arc<nanocode_gatelog::MemoryGates>) -> Arc<nanocode_gates::GateFacts> {
    Arc::new(nanocode_gates::GateFacts::new(nanocode_gates::GateConfig {
        store: Arc::clone(gates) as nanocode_gates::SharedGates,
        policy: nanocode_gates::Policy {
            codec: nanocode_gatelog::Codec::Plain,
            at_risk: nanocode_gatelog::AtRisk { max: None },
            seen: nanocode_gates::Window::Turns(2),
            thinking: nanocode_gatelog::ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
        tools: Arc::new(NoEffects),
        workspace: None,
    }))
}

fn runtime(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
) -> Result<Nanocode, String> {
    let client =
        ClaudeClient::messages_api(BASE_URL, "sk-sim", Duration::from_secs(10), CRASH_AFTER * 2)
            .map_err(|error| format!("claude client: {error}"))?
            .with_transport(ClaudeWire(Arc::clone(wire)));
    Nanocode::builder(crate::context())
        .tools_factory(|_| Tools::builder().without_defaults().build())
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .gates(facts(gates))
        .claude(nanocode::ClaudeHarness::new(client))
        .build()
        .map_err(|error| format!("runtime: {error}"))
}

async fn open_agent_model(
    nanocode: &Nanocode,
    session_id: &str,
    model: ClaudeModel,
) -> Result<nanocode::Agent, String> {
    let (agent, _events) = nanocode
        .spawn()
        .session_id(session_id)
        .backend::<nanocode::Claude>()
        .model(model)
        .build()
        .await
        .map_err(|error| format!("open: {error}"))?;
    Ok(agent)
}

async fn open_agent(nanocode: &Nanocode, session_id: &str) -> Result<nanocode::Agent, String> {
    open_agent_model(nanocode, session_id, ClaudeModel::Opus55).await
}

fn image_prompt(text: &str, image: &str) -> Prompt {
    Prompt::content([
        UserInput::Text {
            text: text.to_owned(),
        },
        UserInput::Image {
            image_url: image.to_owned(),
            detail: None,
        },
    ])
}

async fn recorded_prompt(
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    session_id: &str,
    turn_id: &str,
) -> Result<Prompt, String> {
    let store = nanocode_gates::GateStateStore::new(facts(gates));
    let logs = nanocode_durability_core::StateStore::facts(&store)
        .ok_or("gate store serves no fact logs")?;
    let replay = logs
        .scoped(session_id, true)
        .replay()
        .await
        .map_err(|error| format!("replay: {error}"))?;
    replay
        .facts
        .iter()
        .find_map(|(_, fact)| match fact {
            nanocode_durability_core::Fact::Input(input)
                if input.turn == turn_id
                    && matches!(input.kind, nanocode_durability_core::InputKind::Prompt) =>
            {
                match &input.value {
                    nanocode_durability_core::Value::Inline(raw) => {
                        serde_json::from_str::<Prompt>(raw.get()).ok()
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .ok_or_else(|| format!("prompt for {turn_id} was not recorded"))
}

async fn ask(agent: &nanocode::Agent, id: &str, prompt: Prompt) -> Result<String, String> {
    agent
        .prompt(PromptRequest::new(prompt).request_id(id))
        .await
        .map_err(|error| format!("{id} was refused: {error}"))?
        .result()
        .await
        .map(|reply| reply.final_message)
        .map_err(|error| format!("{id} failed: {error}"))
}

async fn ask_routed(agent: &nanocode::Agent, id: &str, prompt: Prompt) -> Result<String, String> {
    match agent
        .route_prompt_request(PromptRequest::new(prompt).request_id(id))
        .await
        .map_err(|error| format!("{id} route was refused: {error}"))?
    {
        PromptRoute::Started(turn) => turn
            .result()
            .await
            .map(|reply| reply.final_message)
            .map_err(|error| format!("{id} failed: {error}")),
        PromptRoute::Steered => Err(format!("{id} was steered on an idle session")),
    }
}

async fn run(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let agent = open_agent(&nanocode, SESSION).await?;
    let shown = image_prompt("read the chart", image);
    let first = ask(&agent, "turn-image", shown).await?;
    let next = ask(&agent, "turn-continue", Prompt::new("continue")).await?;
    if (first.as_str(), next.as_str()) != ("reply 2", "reply 3") {
        return Err(format!("replies were {first:?} and {next:?}"));
    }
    Ok(())
}

async fn run_routed_start(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let agent = open_agent(&nanocode, ROUTED_SESSION).await?;
    let shown = image_prompt("read the routed chart", image);
    let first = ask_routed(&agent, "turn-routed", shown).await?;
    let next = ask(&agent, "turn-routed-continue", Prompt::new("continue")).await?;
    if (first.as_str(), next.as_str()) != ("reply 2", "reply 3") {
        return Err(format!("routed replies were {first:?} and {next:?}"));
    }
    Ok(())
}

async fn run_routed_steer(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let agent = open_agent(&nanocode, STEER_SESSION).await?;
    let shown = image_prompt("steer with chart", image);
    let turn = agent
        .prompt(PromptRequest::new("start").request_id("turn-active"))
        .await
        .map_err(|error| format!("active turn refused: {error}"))?;
    while !wire.entered.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    match agent
        .route_prompt_request(PromptRequest::new(shown.clone()).request_id("steer-routed"))
        .await
        .map_err(|error| format!("routed steer refused: {error}"))?
    {
        PromptRoute::Steered => {}
        PromptRoute::Started(_) => return Err("routed steer started a turn".to_owned()),
    }
    let receipt = agent
        .steer_receipt("steer-routed".to_owned(), shown.clone())
        .await
        .map_err(|error| format!("steer_receipt failed: {error}"))?;
    if receipt != SteerReceiptStatus::Accepted {
        return Err(format!("steer_receipt returned {receipt:?}, not Accepted"));
    }
    match agent
        .route_prompt_request(PromptRequest::new(shown.clone()).request_id("steer-routed"))
        .await
        .map_err(|error| format!("routed steer retry refused: {error}"))?
    {
        PromptRoute::Steered => {}
        PromptRoute::Started(_) => return Err("routed steer retry started a turn".to_owned()),
    }
    turn.steer_with_id("steer-direct".to_owned(), shown.clone())
        .await
        .map_err(|error| format!("steer_with_id failed: {error}"))?;
    match agent
        .route_prompt_request(PromptRequest::new(shown.clone()).request_id("steer-direct"))
        .await
        .map_err(|error| format!("route retry after steer_with_id refused: {error}"))?
    {
        PromptRoute::Steered => {}
        PromptRoute::Started(_) => {
            return Err("route retry after steer_with_id started a turn".to_owned());
        }
    }
    turn.cancel()
        .await
        .map_err(|error| format!("cancel active turn: {error}"))?;
    wire.released.store(true, Ordering::Release);
    let _ = turn.result().await;
    let carried = agent
        .prompt(
            PromptRequest::new("carry")
                .request_id("turn-carry")
                .carry_steer("steer-routed", shown.clone()),
        )
        .await
        .map_err(|error| format!("carry_steer refused: {error}"))?
        .result()
        .await
        .map_err(|error| format!("carry_steer failed: {error}"))?;
    if carried.final_message != "reply 2" {
        return Err(format!("carry reply was {:?}", carried.final_message));
    }
    Ok(())
}

fn check_request(body: &str, expected: usize) -> Result<(), String> {
    let request: Value =
        serde_json::from_str(body).map_err(|error| format!("invalid request: {error}"))?;
    let images: Vec<&str> = request["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter(|block| block["type"] == "image")
        .filter_map(|block| block["source"]["data"].as_str())
        .collect();
    if images.len() != expected {
        return Err(format!(
            "a request carried {} images, not {expected}",
            images.len()
        ));
    }
    for data in images {
        let bytes = STANDARD
            .decode(data)
            .map_err(|_| "a request carried invalid image base64".to_owned())?;
        if bytes.is_empty() || bytes.len() > LIMIT_BYTES {
            return Err(format!("a request carried a {} byte image", bytes.len()));
        }
    }
    Ok(())
}

fn check_crash_retry(
    seed: u64,
    clock: &Arc<Clock>,
    label: &str,
    image: &str,
    routed: bool,
) -> Result<u64, String> {
    let wire = Wire::new(true, false);
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    let first = if routed {
        epoch(seed, clock, label, run_routed_start(&wire, &gates, image))
    } else {
        epoch(seed, clock, label, run(&wire, &gates, image))
    };
    match first {
        (Ended::Crashed, None) => {}
        (ended, result) => {
            return Err(format!(
                "{label}: ended {ended:?} with {result:?} before the crash"
            ));
        }
    }
    wire.hang.store(false, Ordering::Release);
    let retry_label = format!("{label} retry");
    let second = if routed {
        epoch(
            seed,
            clock,
            &retry_label,
            run_routed_start(&wire, &gates, image),
        )
    } else {
        epoch(seed, clock, &retry_label, run(&wire, &gates, image))
    };
    match second {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => return Err(format!("{label}: {error}")),
        (ended, _) => return Err(format!("{label}: retry ended {ended:?}")),
    }
    let calls = wire.calls.load(Ordering::Acquire);
    if calls != 3 {
        return Err(format!("{label}: made {calls} model calls, not 3"));
    }
    wire.bodies
        .get()
        .iter()
        .try_for_each(|body| check_request(body, 1))
        .map_err(|error| format!("{label}: {error}"))?;
    Ok(calls)
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn exact_limit_png() -> String {
    let base = encode_png(&Image::new(1, 1, Pixels::Rgb8(vec![0, 0, 0])).expect("1x1 image"));
    let iend = base.len() - 12;
    let payload_len = LIMIT_BYTES - base.len() - 12;
    let mut chunk = Vec::with_capacity(4 + payload_len);
    chunk.extend_from_slice(b"tEXt");
    chunk.extend_from_slice(b"a\0");
    chunk.resize(4 + payload_len, b'b');
    let mut png = Vec::with_capacity(LIMIT_BYTES);
    png.extend_from_slice(&base[..iend]);
    png.extend_from_slice(&u32::try_from(payload_len).expect("u32").to_be_bytes());
    png.extend_from_slice(&chunk);
    png.extend_from_slice(&crc32(&chunk).to_be_bytes());
    png.extend_from_slice(&base[iend..]);
    assert_eq!(png.len(), LIMIT_BYTES, "exact 5 MiB PNG");
    let url = format!("data:image/png;base64,{}", STANDARD.encode(png));
    assert!(
        url.len() > LIMIT_BYTES / 3 * 4,
        "header pushes full data URL past 4/3 limit"
    );
    url
}

async fn run_reopened_receipt(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let (agent, _events) = nanocode
        .open_session(STEER_SESSION)
        .await
        .map_err(|error| format!("reopen: {error}"))?;
    let shown = image_prompt("steer with chart", image);
    let receipt = agent
        .steer_receipt("steer-routed".to_owned(), shown)
        .await
        .map_err(|error| format!("reopened steer_receipt failed: {error}"))?;
    if receipt != SteerReceiptStatus::Accepted {
        return Err(format!(
            "reopened steer_receipt returned {receipt:?}, not Accepted"
        ));
    }
    Ok(())
}

async fn run_exact_limit(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let agent = open_agent(&nanocode, EXACT_SESSION).await?;
    let shown = image_prompt("exact 5 MiB", image);
    let reply = ask(&agent, "turn-exact", shown).await?;
    if reply != "reply 1" {
        return Err(format!("exact limit reply was {reply:?}"));
    }
    let recorded = recorded_prompt(gates, EXACT_SESSION, "turn-exact").await?;
    let nanocode_agent_core::input::PromptInput::Content(items) = recorded.instruction else {
        return Err("exact limit prompt lost content items".to_owned());
    };
    let kept = items
        .iter()
        .any(|item| matches!(item, UserInput::Image { image_url, .. } if image_url == image));
    if !kept {
        return Err("exact 5 MiB image was needlessly resized when recorded".to_owned());
    }
    Ok(())
}

async fn run_resume_steer_crash(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let agent = open_agent(&nanocode, RESUME_STEER_SESSION).await?;
    let shown = image_prompt("steer across resume", image);
    let turn = agent
        .prompt(PromptRequest::new("start").request_id("turn-resume"))
        .await
        .map_err(|error| format!("active turn refused: {error}"))?;
    while !wire.entered.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    turn.steer_with_id("steer-resume".to_owned(), shown)
        .await
        .map_err(|error| format!("steer_with_id failed: {error}"))?;
    agent
        .acknowledge()
        .await
        .map_err(|error| format!("acknowledge failed: {error}"))?;
    nanocode_platform::sleep(CRASH_AFTER * 2).await;
    Ok(())
}

async fn run_resume_steer_after(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let (agent, _events) = nanocode
        .open_session(RESUME_STEER_SESSION)
        .await
        .map_err(|error| format!("reopen: {error}"))?;
    let shown = image_prompt("steer across resume", image);
    let turn = agent
        .prompt(PromptRequest::new("start").request_id("turn-resume"))
        .await
        .map_err(|error| format!("resume turn refused: {error}"))?;
    while !wire.entered.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    turn.steer_with_id("steer-resume".to_owned(), shown.clone())
        .await
        .map_err(|error| format!("steer_with_id retry after resume failed: {error}"))?;
    let receipt = agent
        .steer_receipt("steer-resume".to_owned(), shown.clone())
        .await
        .map_err(|error| format!("steer_receipt after resume failed: {error}"))?;
    if receipt != SteerReceiptStatus::Accepted {
        return Err(format!(
            "steer_receipt after resume returned {receipt:?}, not Accepted"
        ));
    }
    turn.cancel()
        .await
        .map_err(|error| format!("cancel resumed turn: {error}"))?;
    wire.released.store(true, Ordering::Release);
    let _ = turn.result().await;
    let carried = agent
        .prompt(
            PromptRequest::new("carry after resume")
                .request_id("turn-resume-carry")
                .carry_steer("steer-resume", shown),
        )
        .await
        .map_err(|error| format!("carry_steer after resume refused: {error}"))?
        .result()
        .await
        .map_err(|error| format!("carry_steer after resume failed: {error}"))?;
    if carried.final_message != "reply 3" {
        return Err(format!(
            "carry after resume reply was {:?}",
            carried.final_message
        ));
    }
    Ok(())
}

async fn run_cold_steer_first(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let agent = open_agent(&nanocode, COLD_ROUTE_SESSION).await?;
    let shown = image_prompt("steer before cold reopen", image);
    let turn = agent
        .prompt(PromptRequest::new("start").request_id("turn-cold"))
        .await
        .map_err(|error| format!("active turn refused: {error}"))?;
    while !wire.entered.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    turn.steer_with_id("steer-direct-cold".to_owned(), shown)
        .await
        .map_err(|error| format!("steer_with_id failed: {error}"))?;
    wire.released.store(true, Ordering::Release);
    turn.result()
        .await
        .map_err(|error| format!("cold first turn failed: {error}"))?;
    let _ = ask(&agent, "turn-cold-2", Prompt::new("follow up 1")).await?;
    let _ = ask(&agent, "turn-cold-3", Prompt::new("follow up 2")).await?;
    Ok(())
}

async fn run_cold_steer_route_retry(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let (agent, _events) = nanocode
        .open_session(COLD_ROUTE_SESSION)
        .await
        .map_err(|error| format!("reopen: {error}"))?;
    let shown = image_prompt("steer before cold reopen", image);
    let calls_before = wire.calls.load(Ordering::Acquire);
    match agent
        .route_prompt_request(PromptRequest::new(shown).request_id("steer-direct-cold"))
        .await
        .map_err(|error| format!("cold route retry refused: {error}"))?
    {
        PromptRoute::Steered => {}
        PromptRoute::Started(turn) => {
            let _ = turn.result().await;
            return Err("cold route retry replayed steer as a new turn".to_owned());
        }
    }
    let calls_after = wire.calls.load(Ordering::Acquire);
    if calls_after != calls_before {
        return Err(format!(
            "cold route retry made {} extra model calls",
            calls_after - calls_before
        ));
    }
    if agent
        .route_prompt_request(
            PromptRequest::new("different prompt").request_id("steer-direct-cold"),
        )
        .await
        .is_ok()
    {
        return Err("cold route conflict unexpectedly succeeded".to_owned());
    }
    Ok(())
}

async fn run_sonnet_inbox_first(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
) -> Result<Prompt, String> {
    let nanocode = runtime(wire, gates)?;
    let agent = open_agent_model(&nanocode, SONNET_SESSION, ClaudeModel::Sonnet46).await?;
    let shown = image_prompt("sonnet inbox steer", image);
    let _ = ask(&agent, "turn-sonnet-seed", shown.clone()).await?;
    let bounded = recorded_prompt(gates, SONNET_SESSION, "turn-sonnet-seed").await?;
    wire.reset_hold(true);
    let turn = agent
        .prompt(PromptRequest::new("start").request_id("turn-sonnet-active"))
        .await
        .map_err(|error| format!("sonnet active turn refused: {error}"))?;
    while !wire.entered.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    match agent
        .route_prompt_request(PromptRequest::new(shown.clone()).request_id("steer-sonnet"))
        .await
        .map_err(|error| format!("sonnet routed steer refused: {error}"))?
    {
        PromptRoute::Steered => {}
        PromptRoute::Started(_) => return Err("sonnet routed steer started a turn".to_owned()),
    }
    let live_bounded = agent
        .steer_receipt("steer-sonnet".to_owned(), bounded.clone())
        .await
        .map_err(|error| format!("sonnet live bounded steer_receipt failed: {error}"))?;
    if live_bounded != SteerReceiptStatus::Accepted {
        return Err(format!(
            "sonnet live bounded steer_receipt returned {live_bounded:?}, not Accepted"
        ));
    }
    let live_orig = agent
        .steer_receipt("steer-sonnet".to_owned(), shown)
        .await
        .map_err(|error| format!("sonnet live orig steer_receipt failed: {error}"))?;
    if live_orig != SteerReceiptStatus::Accepted {
        return Err(format!(
            "sonnet live orig steer_receipt returned {live_orig:?}, not Accepted"
        ));
    }
    wire.released.store(true, Ordering::Release);
    turn.result()
        .await
        .map_err(|error| format!("sonnet active turn failed: {error}"))?;
    Ok(bounded)
}

async fn run_sonnet_inbox_reopened(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    image: &str,
    bounded: Prompt,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let (agent, _events) = nanocode
        .open_session(SONNET_SESSION)
        .await
        .map_err(|error| format!("sonnet reopen: {error}"))?;
    let shown = image_prompt("sonnet inbox steer", image);
    let reopened_bounded = agent
        .steer_receipt("steer-sonnet".to_owned(), bounded)
        .await
        .map_err(|error| format!("sonnet reopened bounded steer_receipt failed: {error}"))?;
    if reopened_bounded != SteerReceiptStatus::Accepted {
        return Err(format!(
            "sonnet reopened bounded steer_receipt returned {reopened_bounded:?}, not Accepted"
        ));
    }
    let reopened_orig = agent
        .steer_receipt("steer-sonnet".to_owned(), shown.clone())
        .await
        .map_err(|error| format!("sonnet reopened orig steer_receipt failed: {error}"))?;
    if reopened_orig != SteerReceiptStatus::Accepted {
        return Err(format!(
            "sonnet reopened orig steer_receipt returned {reopened_orig:?}, not Accepted"
        ));
    }
    let calls_before = wire.calls.load(Ordering::Acquire);
    match agent
        .route_prompt_request(PromptRequest::new(shown).request_id("steer-sonnet"))
        .await
        .map_err(|error| format!("sonnet reopened route retry refused: {error}"))?
    {
        PromptRoute::Steered => {}
        PromptRoute::Started(turn) => {
            let _ = turn.result().await;
            return Err("sonnet reopened route retry started a new turn".to_owned());
        }
    }
    if wire.calls.load(Ordering::Acquire) != calls_before {
        return Err("sonnet reopened route retry made extra model calls".to_owned());
    }
    Ok(())
}

fn check_routed_steer(seed: u64, clock: &Arc<Clock>, image: &str) -> Result<u64, String> {
    let wire = Wire::new(false, true);
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    match epoch(
        seed,
        clock,
        "prompt_image steer",
        run_routed_steer(&wire, &gates, image),
    ) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => return Err(format!("prompt_image steer: {error}")),
        (ended, _) => return Err(format!("prompt_image steer: ended {ended:?}")),
    }
    match epoch(
        seed,
        clock,
        "prompt_image steer reopened",
        run_reopened_receipt(&wire, &gates, image),
    ) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => return Err(format!("prompt_image steer: {error}")),
        (ended, _) => return Err(format!("prompt_image steer reopened: ended {ended:?}")),
    }
    let calls = wire.calls.load(Ordering::Acquire);
    if calls != 2 {
        return Err(format!(
            "prompt_image steer: made {calls} model calls, not 2"
        ));
    }
    let bodies = wire.bodies.get();
    check_request(&bodies[0], 0).map_err(|error| format!("prompt_image steer: {error}"))?;
    check_request(&bodies[1], 1).map_err(|error| format!("prompt_image steer: {error}"))?;
    Ok(calls)
}

fn check_resume_steer(seed: u64, clock: &Arc<Clock>, image: &str) -> Result<u64, String> {
    let wire = Wire::new(false, true);
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    match epoch(
        seed,
        clock,
        "prompt_image resume steer crash",
        run_resume_steer_crash(&wire, &gates, image),
    ) {
        (Ended::Crashed, None) => {}
        (ended, result) => {
            return Err(format!(
                "prompt_image resume steer: ended {ended:?} with {result:?} before crash"
            ));
        }
    }
    wire.reset_hold(true);
    match epoch(
        seed,
        clock,
        "prompt_image resume steer after",
        run_resume_steer_after(&wire, &gates, image),
    ) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => {
            return Err(format!("prompt_image resume steer: {error}"));
        }
        (ended, _) => return Err(format!("prompt_image resume steer: ended {ended:?}")),
    }
    let calls = wire.calls.load(Ordering::Acquire);
    if calls != 3 {
        return Err(format!(
            "prompt_image resume steer: made {calls} model calls, not 3"
        ));
    }
    let bodies = wire.bodies.get();
    check_request(&bodies[2], 1).map_err(|error| format!("prompt_image resume steer: {error}"))?;
    Ok(calls)
}

fn check_cold_route_retry(seed: u64, clock: &Arc<Clock>, image: &str) -> Result<u64, String> {
    let wire = Wire::new(false, true);
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    match epoch(
        seed,
        clock,
        "prompt_image cold steer",
        run_cold_steer_first(&wire, &gates, image),
    ) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => {
            return Err(format!("prompt_image cold steer: {error}"));
        }
        (ended, _) => return Err(format!("prompt_image cold steer: ended {ended:?}")),
    }
    match epoch(
        seed,
        clock,
        "prompt_image cold route retry",
        run_cold_steer_route_retry(&wire, &gates, image),
    ) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => {
            return Err(format!("prompt_image cold steer: {error}"));
        }
        (ended, _) => return Err(format!("prompt_image cold route retry: ended {ended:?}")),
    }
    Ok(wire.calls.load(Ordering::Acquire))
}

fn check_sonnet_inbox(seed: u64, clock: &Arc<Clock>, image: &str) -> Result<u64, String> {
    let wire = Wire::new(false, false);
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    let bounded = match epoch(
        seed,
        clock,
        "prompt_image sonnet first",
        run_sonnet_inbox_first(&wire, &gates, image),
    ) {
        (Ended::Finished, Some(Ok(bounded))) => bounded,
        (Ended::Finished, Some(Err(error))) => {
            return Err(format!("prompt_image sonnet: {error}"));
        }
        (ended, _) => return Err(format!("prompt_image sonnet: ended {ended:?}")),
    };
    match epoch(
        seed,
        clock,
        "prompt_image sonnet reopened",
        run_sonnet_inbox_reopened(&wire, &gates, image, bounded),
    ) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => {
            return Err(format!("prompt_image sonnet: {error}"));
        }
        (ended, _) => return Err(format!("prompt_image sonnet reopened: ended {ended:?}")),
    }
    Ok(wire.calls.load(Ordering::Acquire))
}

fn check_exact_limit(seed: u64, clock: &Arc<Clock>) -> Result<u64, String> {
    let image = exact_limit_png();
    let wire = Wire::new(false, false);
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    match epoch(
        seed,
        clock,
        "prompt_image exact",
        run_exact_limit(&wire, &gates, &image),
    ) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => return Err(format!("prompt_image exact: {error}")),
        (ended, _) => return Err(format!("prompt_image exact: ended {ended:?}")),
    }
    Ok(wire.calls.load(Ordering::Acquire))
}

async fn reject_prompt(
    agent: &nanocode::Agent,
    id: &str,
    prompt: Prompt,
    reason: &str,
    routed: bool,
) -> Result<(), String> {
    let request = PromptRequest::new(prompt).request_id(id);
    let result = if routed {
        agent.route_prompt_request(request).await.map(drop)
    } else {
        agent.prompt(request).await.map(drop)
    };
    match result {
        Err(nanocode::NanocodeError::InvalidRequest(error)) if error.contains(reason) => Ok(()),
        other => Err(format!("{id}: expected {reason}, got {:?}", other.err())),
    }
}

struct RefusedCase {
    session: &'static str,
    prompt: Prompt,
    reason: &'static str,
    routed: bool,
}

async fn run_refused_prompt(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    case: RefusedCase,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let agent = open_agent(&nanocode, case.session).await?;
    ask(&agent, "turn-before-refusal", Prompt::new("first")).await?;
    reject_prompt(
        &agent,
        "turn-refused",
        case.prompt,
        case.reason,
        case.routed,
    )
    .await?;
    let reply = ask(&agent, "turn-after-refusal", Prompt::new("next")).await?;
    if reply != "reply 2" {
        return Err(format!("next prompt after refusal returned {reply:?}"));
    }
    Ok(())
}

async fn reopen_after_refusal(
    wire: &Arc<Wire>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    session: &str,
) -> Result<(), String> {
    let nanocode = runtime(wire, gates)?;
    let (agent, _events) = nanocode
        .open_session(session)
        .await
        .map_err(|error| format!("reopen after refusal: {error}"))?;
    if recorded_prompt(gates, session, "turn-refused")
        .await
        .is_ok()
    {
        return Err("refused prompt was recorded".to_owned());
    }
    let reply = ask(&agent, "turn-reopened", Prompt::new("reopened")).await?;
    if reply != "reply 3" {
        return Err(format!("reopened after refusal returned {reply:?}"));
    }
    Ok(())
}

fn check_refused(seed: u64, clock: &Arc<Clock>, case: RefusedCase) -> Result<u64, String> {
    let wire = Wire::new(false, false);
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    let session = case.session;
    let label = case.reason;
    let outcomes = [
        epoch(seed, clock, label, run_refused_prompt(&wire, &gates, case)),
        epoch(
            seed,
            clock,
            label,
            reopen_after_refusal(&wire, &gates, session),
        ),
    ];
    let errors: Vec<_> = outcomes
        .into_iter()
        .filter_map(|(ended, result)| match (ended, result) {
            (Ended::Finished, Some(result)) => result.err(),
            (ended, _) => Some(format!("refused prompt scenario ended {ended:?}")),
        })
        .collect();
    if !errors.is_empty() {
        return Err(format!("{label}: {}", errors.join(" | ")));
    }
    Ok(wire.calls.load(Ordering::Acquire))
}

fn refused_cases() -> [RefusedCase; 2] {
    let small = format!(
        "data:image/png;base64,{}",
        STANDARD.encode(encode_png(
            &Image::new(1, 1, Pixels::Rgb8(vec![0, 0, 0])).expect("1x1 image"),
        ))
    );
    let image = |url: &str| UserInput::Image {
        image_url: url.to_owned(),
        detail: None,
    };
    let large = exact_limit_png();
    [
        RefusedCase {
            session: REFUSED_SESSION,
            prompt: Prompt::content((0..21).map(|_| image(&small))),
            reason: "20 images",
            routed: false,
        },
        RefusedCase {
            session: REFUSED_BYTES_SESSION,
            prompt: Prompt::content((0..4).map(|_| image(&large)).chain([image(&small)])),
            reason: "20 MiB",
            routed: true,
        },
    ]
}

pub fn check(seed: u64) -> Result<u64, String> {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let image = oversized(&mut Rng::derive(seed, "prompt_image"));
    let mut calls = 0;
    let mut errors = Vec::new();
    for result in [
        check_crash_retry(seed, &clock, "prompt_image", &image, false),
        check_crash_retry(seed, &clock, "prompt_image routed", &image, true),
        check_routed_steer(seed, &clock, &image),
        check_resume_steer(seed, &clock, &image),
        check_cold_route_retry(seed, &clock, &image),
        check_sonnet_inbox(seed, &clock, &image),
        check_exact_limit(seed, &clock),
    ]
    .into_iter()
    .chain(refused_cases().map(|case| check_refused(seed, &clock, case)))
    {
        match result {
            Ok(count) => calls += count,
            Err(error) => errors.push(error),
        }
    }
    if !errors.is_empty() {
        return Err(errors.join(" | "));
    }
    Ok(calls)
}
