use std::path::{Path, PathBuf};

use nanocode_agent_core::events::{AgentEvent, AgentEventData, AgentEventKind, ToolEvent};
use nanocode_durability::{BlobUrl, MemoryBlobStore};
use nanocode_http::layer::{BoxFuture, Error as HttpError, Request, Response, Sender};
use nanocode_http::types::StatusCode;
use nanocode_process_contracts::{FileHost, ProcessFuture};
use nanocode_tool_host::ToolDefinition;
use nanocode_tool_host::image::{
    Encoding, Format, Image, ImageHistory, Pixels, encode, encode_png,
};
use nanocode_types_core::tools::{ToolOutputBody, ToolOutputContent};

use super::*;

struct ScriptedSender {
    bodies: Atom<Vec<Value>>,
    chunks: Atom<VecDeque<Value>>,
}

impl ScriptedSender {
    fn new(chunks: Vec<Value>) -> Arc<Self> {
        Arc::new(Self {
            bodies: Atom::new(Vec::new()),
            chunks: Atom::new(chunks.into()),
        })
    }
}

impl Sender for ScriptedSender {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        Box::pin(async move {
            let bytes = request.body.collect().await?;
            let value = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
            self.bodies.update(|bodies| bodies.push(value.clone()));
            let next = self
                .chunks
                .update(VecDeque::pop_front)
                .unwrap_or_else(|| stop_chunk("fallback"));
            let body = format!("data: {next}\n\n");
            Ok(Response::new(
                StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

fn stop_chunk(text: &str) -> Value {
    finish_chunk(vec![json!({"text": text})], Some("STOP"))
}

fn finish_chunk(parts: Vec<Value>, reason: Option<&str>) -> Value {
    let mut candidate = json!({"content": {"role": "model", "parts": parts}});
    if let Some(reason) = reason {
        candidate["finishReason"] = json!(reason);
    }
    json!({
        "candidates": [candidate],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        "modelVersion": "gemini-4-neon"
    })
}

struct ImageFiles {
    entries: BTreeMap<PathBuf, Vec<u8>>,
}

impl FileHost for ImageFiles {
    fn read<'a>(&'a self, path: &'a Path) -> ProcessFuture<'a, Result<Option<String>, String>> {
        Box::pin(async move {
            self.entries
                .get(path)
                .map(|bytes| String::from_utf8(bytes.clone()).map_err(|e| e.to_string()))
                .transpose()
        })
    }

    fn write<'a>(
        &'a self,
        _path: &'a Path,
        _contents: &'a str,
    ) -> ProcessFuture<'a, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }

    fn remove<'a>(&'a self, _path: &'a Path) -> ProcessFuture<'a, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }

    fn append<'a>(
        &'a self,
        _path: &'a Path,
        _contents: &'a str,
    ) -> ProcessFuture<'a, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }

    fn read_bytes<'a>(
        &'a self,
        path: &'a Path,
    ) -> ProcessFuture<'a, Result<Option<Vec<u8>>, String>> {
        Box::pin(async move { Ok(self.entries.get(path).cloned()) })
    }

    fn write_bytes<'a>(
        &'a self,
        _path: &'a Path,
        _bytes: &'a [u8],
    ) -> ProcessFuture<'a, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
}

struct Fixtures {
    png_b64: String,
    jpeg_b64: String,
    webp_b64: String,
    pdf_b64: String,
    large_png_b64: String,
    large_pdf_b64: String,
    large_audio_b64: String,
    files: Arc<ImageFiles>,
}

fn add_edge_fixtures(entries: &mut BTreeMap<PathBuf, Vec<u8>>) {
    entries.insert(
        PathBuf::from("/sim/corrupt.png"),
        b"\x89PNG\r\n\x1a\nnot-a-valid-png".to_vec(),
    );
    entries.insert(PathBuf::from("/sim/junk.png"), vec![0x00, 0x01, 0x02, 0xFF]);
    entries.insert(
        PathBuf::from("/sim/badext.png"),
        b"<html>404</html>\n".to_vec(),
    );
    entries.insert(PathBuf::from("/sim/empty.png"), Vec::new());
    entries.insert(
        PathBuf::from("/sim/bm25.txt"),
        b"BM25 ranking algorithm\nline 2\n".to_vec(),
    );
    let mut oversized = vec![0u8; nanocode_backend_antigravity_tools::MAX_IMAGE_BYTES + 1];
    if let Some(header) = oversized.get_mut(..8) {
        header.copy_from_slice(b"\x89PNG\r\n\x1a\n");
    }
    entries.insert(PathBuf::from("/sim/oversized.png"), oversized);
}

fn build_fixtures() -> Result<Fixtures, String> {
    let image = Image::new(
        2,
        2,
        Pixels::Rgb8(vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]),
    )
    .ok_or("2x2 rgb image dimensions match buffer")?;
    let png = encode_png(&image);
    let jpeg = encode(Encoding {
        exif: None,
        format: Format::Jpeg,
        icc_profile: None,
        image: &image,
        quality: 85,
    })
    .map_err(|e| format!("encode jpeg: {e}"))?;
    let webp = encode(Encoding {
        exif: None,
        format: Format::WebP,
        icc_profile: None,
        image: &image,
        quality: 85,
    })
    .map_err(|e| format!("encode webp: {e}"))?;
    let gif: Vec<u8> = vec![
        b'G', b'I', b'F', b'8', b'9', b'a', 1, 0, 1, 0, 0x80, 0, 0, 255, 0, 0, 0, 0, 0, 0x2C, 0, 0,
        0, 0, 1, 0, 1, 0, 0, 2, 2, 0x4C, 1, 0, 0x3B,
    ];
    let bmp: Vec<u8> = vec![
        b'B', b'M', 58, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0, 40, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        0, 24, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        255, 0,
    ];
    let mut entries = BTreeMap::new();
    entries.insert(PathBuf::from("/sim/valid.png"), png.clone());
    entries.insert(PathBuf::from("/sim/noext"), png.clone());
    entries.insert(PathBuf::from("/sim/photo.jpg"), jpeg.clone());
    entries.insert(PathBuf::from("/sim/pic.webp"), webp.clone());
    entries.insert(PathBuf::from("/sim/anim.gif"), gif);
    entries.insert(PathBuf::from("/sim/noext_bmp"), bmp);
    add_edge_fixtures(&mut entries);
    let pdf = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n";
    entries.insert(PathBuf::from("/sim/doc.pdf"), pdf.to_vec());
    entries.insert(
        PathBuf::from("/sim/clip.webm"),
        vec![0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x86, 0x81, 0x01, 0x00],
    );
    entries.insert(
        PathBuf::from("/sim/clip.mp4"),
        b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp41".to_vec(),
    );
    entries.insert(
        PathBuf::from("/sim/noext_avif"),
        b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00avifmif1".to_vec(),
    );
    entries.insert(
        PathBuf::from("/sim/noext_m4a"),
        b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00M4A isom".to_vec(),
    );
    let mut rng = Rng::derive(0, "antigravity inline media");
    let noise = (0..768)
        .map(|_| rng.draw().to_le_bytes()[0])
        .collect::<Vec<_>>();
    let large_image = Image::new(16, 16, Pixels::Rgb8(noise.clone()))
        .ok_or("16x16 rgb image dimensions match buffer")?;
    let large_png = encode_png(&large_image);
    let large_pdf = [b"%PDF-1.4\n".as_slice(), noise.as_slice()].concat();
    let large_audio = [b"RIFF".as_slice(), noise.as_slice()].concat();
    let large_png_b64 = nanocode_sys::base64::STANDARD.encode(&large_png);
    let large_pdf_b64 = nanocode_sys::base64::STANDARD.encode(&large_pdf);
    let large_audio_b64 = nanocode_sys::base64::STANDARD.encode(&large_audio);
    entries.insert(PathBuf::from("/sim/large.png"), large_png);
    entries.insert(PathBuf::from("/sim/large.pdf"), large_pdf);
    Ok(Fixtures {
        png_b64: nanocode_sys::base64::STANDARD.encode(&png),
        jpeg_b64: nanocode_sys::base64::STANDARD.encode(&jpeg),
        webp_b64: nanocode_sys::base64::STANDARD.encode(&webp),
        pdf_b64: nanocode_sys::base64::STANDARD.encode(pdf),
        large_png_b64,
        large_pdf_b64,
        large_audio_b64,
        files: Arc::new(ImageFiles { entries }),
    })
}

fn test_harness(sender: Arc<dyn Sender>, direct: bool) -> AntigravityHarness {
    let harness = AntigravityHarness::new()
        .endpoint(Endpoint {
            base_url: "http://read-image.sim".to_owned(),
            auth: Auth::ApiKey("sim".to_owned()),
            user_agent: "sim".to_owned(),
            route: Route::GeminiApi,
            notice: None,
        })
        .sender(sender)
        .app_data(std::env::temp_dir().join("nanocode-sim-agy-read-image"))
        .model("gemini-4-neon");
    match direct {
        true => harness.direct_tools_for(|_| true),
        false => harness,
    }
}

fn read_file_call(args: Value) -> Value {
    json!({"functionCall": {"name": "read_file", "args": args}})
}

fn direct_tool_calls() -> Vec<Value> {
    vec![
        read_file_call(json!({"Path": "/sim/valid.png"})),
        read_file_call(json!({"Path": "/sim/noext"})),
        read_file_call(json!({"Path": "/sim/photo.jpg"})),
        read_file_call(json!({"Path": "/sim/pic.webp"})),
        read_file_call(json!({"Path": "/sim/anim.gif"})),
        read_file_call(json!({"Path": "/sim/noext_bmp"})),
        read_file_call(json!({"Path": "/sim/valid.png", "StartLine": 1, "EndLine": 10})),
        read_file_call(json!({"Path": "/sim/bm25.txt"})),
        read_file_call(json!({"Path": "/sim/badext.png"})),
        read_file_call(json!({"Path": "/sim/empty.png"})),
        read_file_call(json!({"Path": "/sim/valid.png", "ByteOffset": -1})),
        read_file_call(json!({"Path": "/sim/corrupt.png"})),
        read_file_call(json!({"Path": "/sim/junk.png"})),
        read_file_call(json!({"Path": "/sim/oversized.png"})),
        read_file_call(json!({"Path": "/sim/doc.pdf"})),
        read_file_call(json!({"Path": "/sim/clip.webm"})),
        read_file_call(json!({"Path": "/sim/clip.mp4"})),
        read_file_call(json!({"Path": "/sim/noext_avif"})),
        read_file_call(json!({"Path": "/sim/noext_m4a"})),
    ]
}

async fn run_direct(kv: &SimSql, fixtures: &Fixtures) -> Result<u64, String> {
    let blobs = Arc::new(MemoryBlobStore::new());
    let tools = nanocode::antigravity::host_tools(
        std::env::temp_dir(),
        std::env::temp_dir().join("nanocode-sim-agy-img"),
        Arc::clone(&fixtures.files) as Arc<dyn FileHost>,
        Arc::new(NoShell),
        crate::context(),
    )
    .map_err(|e| format!("agy img host_tools: {e}"))?;
    let store = nanocode::session_store(kv.store()).map_err(|e| format!("session store: {e}"))?;
    let sender = ScriptedSender::new(vec![
        finish_chunk(direct_tool_calls(), Some("STOP")),
        stop_chunk("inspected direct images"),
        stop_chunk("resumed direct images"),
    ]);
    let runtime = Nanocode::builder(crate::context())
        .tools(tools)
        .durability(store)
        .images(ImageHistory::default().with_blob_store(Arc::clone(&blobs) as _))
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .google(test_harness(Arc::clone(&sender) as Arc<dyn Sender>, true))
        .for_backend::<Gemini>()
        .model("gemini-4-neon")
        .build()
        .map_err(|e| format!("agy img runtime: {e}"))?;
    let (agent, mut events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|e| format!("agy img spawn: {e}"))?;
    agent
        .prompt(PromptRequest::new("read images"))
        .await
        .map_err(|e| format!("agy img admit: {e}"))?
        .result()
        .await
        .map_err(|e| format!("agy img turn: {e}"))?;
    let results = tool_results(&mut events);
    let calls =
        verify_direct_checkpoint_and_resume(&runtime, &agent, &blobs, &sender, fixtures).await?;
    verify_direct_events(&results, fixtures)?;
    Ok(calls)
}

fn tool_result_events(events: &mut nanocode::AgentEvents) -> Vec<(AgentEvent, Value)> {
    let mut results = Vec::new();
    while let Some(event) = events.try_recv() {
        if event.kind == AgentEventKind::ToolResult {
            let value = serde_json::from_str(event.payload.get()).unwrap_or(Value::Null);
            results.push((event, value));
        }
    }
    results
}

fn tool_results(events: &mut nanocode::AgentEvents) -> Vec<Value> {
    tool_result_events(events)
        .into_iter()
        .map(|(_, value)| value)
        .collect()
}

fn verify_direct_events(results: &[Value], fixtures: &Fixtures) -> Result<(), String> {
    let mimes = [
        "image/png",
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/png",
        "image/png",
        "image/png",
    ];
    let texts = [
        "BM25 ranking algorithm",
        "<html>404</html>",
        "File is empty",
        "invalid ByteOffset -1: must be non-negative",
        "unable to decode image",
        "unsupported or corrupt image",
        "exceeds the",
    ];
    let expected = direct_tool_calls().len();
    if results.len() != expected {
        return Err(format!(
            "expected {expected} tool result events, got {}",
            results.len()
        ));
    }
    let (rest, tail) = results.split_at(mimes.len() + texts.len());
    let [pdf, webm, mp4, avif, m4a] = tail else {
        return Err("missing PDF or media error events".to_owned());
    };
    for (event, message) in [
        (webm, "video files are not supported by read_file"),
        (mp4, "video files are not supported by read_file"),
        (avif, "unsupported or corrupt image"),
        (m4a, "audio files are not supported by read_file"),
    ] {
        if !event["result"]
            .as_str()
            .is_some_and(|text| text.contains(message))
        {
            return Err(format!(
                "expected {message:?} in media error event: {event}"
            ));
        }
    }
    let items = pdf["result"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    if !matches!(items, [text, file] if text["type"] == "input_text"
        && text["text"].as_str().is_some_and(|s| s.contains("application/pdf"))
        && file["type"] == "input_file"
        && file["file_data"].as_str().and_then(BlobUrl::parse)
            .is_some_and(|blob| blob.media_type() == "application/pdf"))
    {
        return Err(format!("direct PDF event has no offloaded file: {pdf}"));
    }
    let (media, plain) = rest.split_at(mimes.len());
    verify_direct_media_events(media, &mimes)?;
    for (idx, (event, text)) in plain.iter().zip(texts).enumerate() {
        if !event["result"]
            .as_str()
            .is_some_and(|result| result.contains(text))
        {
            return Err(format!(
                "direct event[{}] expected {text:?}: {event}",
                idx + mimes.len()
            ));
        }
    }
    let raw = Value::from(results).to_string();
    let leaked = [
        &fixtures.png_b64,
        &fixtures.jpeg_b64,
        &fixtures.webp_b64,
        &fixtures.pdf_b64,
    ]
    .into_iter()
    .any(|data| raw.contains(data.as_str()));
    if leaked || raw.contains(";base64,") {
        return Err("direct tool result events leaked inline base64".to_owned());
    }
    Ok(())
}

fn verify_direct_media_events(media: &[Value], mimes: &[&str]) -> Result<(), String> {
    for (idx, (event, mime)) in media.iter().zip(mimes).enumerate() {
        let result = &event["result"];
        let items = result.as_array().map(Vec::as_slice).unwrap_or_default();
        let shown = format!("Showing binary file of type {mime}");
        let texts = items
            .iter()
            .filter(|item| item["type"] == "input_text")
            .filter_map(|item| item["text"].as_str())
            .collect::<Vec<_>>();
        let images = items
            .iter()
            .filter(|item| item["type"] == "input_image")
            .map(|item| item["image_url"].as_str().and_then(BlobUrl::parse))
            .collect::<Vec<_>>();
        let described = matches!(texts.as_slice(), [text] if text.contains(&shown));
        let offloaded = matches!(images.as_slice(), [Some(blob)] if blob.media_type() == *mime);
        if !described || !offloaded || items.len() != 2 {
            return Err(format!(
                "direct event[{idx}] carries no offloaded {mime} part: {event}"
            ));
        }
    }
    Ok(())
}

async fn verify_direct_checkpoint_and_resume(
    runtime: &Nanocode,
    agent: &nanocode::Agent,
    blobs: &MemoryBlobStore,
    sender: &ScriptedSender,
    fixtures: &Fixtures,
) -> Result<u64, String> {
    if blobs.len() < 4 {
        return Err(format!(
            "expected offloaded image blobs, got {}",
            blobs.len()
        ));
    }
    let checkpoint = agent
        .checkpoint()
        .await
        .map_err(|e| format!("agy img checkpoint: {e}"))?;
    let checkpoint_json =
        serde_json::to_string(&checkpoint).map_err(|e| format!("checkpoint json: {e}"))?;
    if !checkpoint_json.contains("nanocode-blob:")
        || checkpoint_json.contains(&fixtures.png_b64)
        || checkpoint_json.contains(&fixtures.jpeg_b64)
    {
        return Err("read_file image checkpoint did not offload inline base64".to_owned());
    }
    let (resumed, _events) = runtime
        .resume(checkpoint)
        .await
        .map_err(|e| format!("agy img resume: {e}"))?;
    resumed
        .prompt(PromptRequest::new("after resume"))
        .await
        .map_err(|e| format!("agy img resume admit: {e}"))?
        .result()
        .await
        .map_err(|e| format!("agy img resume turn: {e}"))?;
    let bodies = sender.bodies.get();
    if bodies.len() != 3 {
        return Err(format!(
            "agy img direct expected 3 requests, got {}",
            bodies.len()
        ));
    }
    for req_idx in [1usize, 2usize] {
        let parts = bodies
            .get(req_idx)
            .and_then(|body| body.pointer("/contents/2/parts"))
            .and_then(Value::as_array)
            .ok_or("agy img direct missing response parts")?;
        verify_direct_parts(parts, fixtures)?;
    }
    Ok(bodies.len() as u64)
}

fn verify_direct_parts(parts: &[Value], fixtures: &Fixtures) -> Result<(), String> {
    if parts.len() != 19 {
        return Err(format!("expected 19 tool responses, got {}", parts.len()));
    }
    verify_direct_image_parts(parts, fixtures)?;
    verify_direct_pdf_part(parts, fixtures)?;
    verify_direct_text_and_error_parts(parts)
}

fn verify_direct_image_parts(parts: &[Value], fixtures: &Fixtures) -> Result<(), String> {
    let exact = [
        (0usize, "image/png", fixtures.png_b64.as_str()),
        (1usize, "image/png", fixtures.png_b64.as_str()),
        (2usize, "image/jpeg", fixtures.jpeg_b64.as_str()),
        (3usize, "image/webp", fixtures.webp_b64.as_str()),
        (6usize, "image/png", fixtures.png_b64.as_str()),
    ];
    for (idx, mime, data) in exact {
        let part = parts
            .get(idx)
            .ok_or_else(|| format!("missing direct response[{idx}]"))?;
        let fr = &part["functionResponse"];
        let out = fr["response"]["output"].as_str().unwrap_or_default();
        let inline = fr.pointer("/parts/0/inlineData");
        if !out.contains(&format!("Showing binary file of type {mime}"))
            || inline.and_then(|v| v["mimeType"].as_str()) != Some(mime)
            || inline.and_then(|v| v["data"].as_str()) != Some(data)
        {
            return Err(format!("direct response[{idx}] mismatch: {part}"));
        }
    }
    for idx in [4usize, 5usize] {
        let part = parts
            .get(idx)
            .ok_or_else(|| format!("missing direct transcoded response[{idx}]"))?;
        let fr = &part["functionResponse"];
        let out = fr["response"]["output"].as_str().unwrap_or_default();
        let inline = fr.pointer("/parts/0/inlineData");
        if !out.contains("Showing binary file of type image/png")
            || inline.and_then(|v| v["mimeType"].as_str()) != Some("image/png")
            || inline
                .and_then(|v| v["data"].as_str())
                .unwrap_or_default()
                .is_empty()
        {
            return Err(format!(
                "direct transcoded response[{idx}] mismatch: {part}"
            ));
        }
    }
    Ok(())
}

fn verify_direct_pdf_part(parts: &[Value], fixtures: &Fixtures) -> Result<(), String> {
    let part = parts.get(14).ok_or("missing direct pdf response")?;
    let fr = &part["functionResponse"];
    let out = fr["response"]["output"].as_str().unwrap_or_default();
    let inline = fr.pointer("/parts/0/inlineData");
    if !out.contains("Read application/pdf")
        || inline.and_then(|v| v["mimeType"].as_str()) != Some("application/pdf")
        || inline.and_then(|v| v["data"].as_str()) != Some(fixtures.pdf_b64.as_str())
    {
        return Err(format!("direct pdf response mismatch: {part}"));
    }
    Ok(())
}

fn verify_direct_text_and_error_parts(parts: &[Value]) -> Result<(), String> {
    let expected_text = [
        (7usize, "BM25 ranking algorithm"),
        (8usize, "<html>404</html>"),
        (9usize, "File is empty"),
    ];
    for (idx, needle) in expected_text {
        let part = parts
            .get(idx)
            .ok_or_else(|| format!("missing direct text response[{idx}]"))?;
        let out = part["functionResponse"]["response"]["output"]
            .as_str()
            .unwrap_or_default();
        if !out.contains(needle) || part["functionResponse"].get("parts").is_some() {
            return Err(format!(
                "direct text response[{idx}] expected {needle:?}, got {part}"
            ));
        }
    }
    let expected_errors = [
        (10usize, "invalid ByteOffset -1: must be non-negative"),
        (11usize, "unable to decode image"),
        (12usize, "unsupported or corrupt image"),
        (13usize, "exceeds the"),
        (15usize, "video files are not supported by read_file"),
        (16usize, "video files are not supported by read_file"),
        (17usize, "unsupported or corrupt image"),
        (18usize, "audio files are not supported by read_file"),
    ];
    for (idx, needle) in expected_errors {
        let part = parts
            .get(idx)
            .ok_or_else(|| format!("missing direct error[{idx}]"))?;
        let err = part["functionResponse"]["response"]["error"]
            .as_str()
            .unwrap_or_default();
        if !err.contains(needle) || part["functionResponse"].get("parts").is_some() {
            return Err(format!(
                "direct error[{idx}] expected {needle:?}, got {part}"
            ));
        }
    }
    Ok(())
}

async fn run_code_mode_turn(
    kv: &SimSql,
    tools: Tools,
    label: &str,
    code: &str,
    prompt: &str,
    reply: &str,
) -> Result<(Arc<Vec<Value>>, Vec<(AgentEvent, Value)>), String> {
    let store = nanocode::session_store(kv.store()).map_err(|e| format!("session store: {e}"))?;
    let sender = ScriptedSender::new(vec![
        finish_chunk(
            vec![
                json!({"functionCall": {"name": "python", "args": {"description": "Read the image", "code": code}}}),
            ],
            Some("STOP"),
        ),
        stop_chunk(reply),
    ]);
    let runtime = Nanocode::builder(crate::context())
        .tools(tools.code_mode_host(crate::simpython::SimPythonHost::code_only()))
        .durability(store)
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .google(test_harness(Arc::clone(&sender) as Arc<dyn Sender>, false))
        .for_backend::<Gemini>()
        .model("gemini-4-neon")
        .build()
        .map_err(|e| format!("{label} runtime: {e}"))?;
    let (agent, mut events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|e| format!("{label} spawn: {e}"))?;
    agent
        .prompt(PromptRequest::new(prompt))
        .await
        .map_err(|e| format!("{label} admit: {e}"))?
        .result()
        .await
        .map_err(|e| format!("{label} turn: {e}"))?;
    Ok((sender.bodies.get(), tool_result_events(&mut events)))
}

async fn run_code_mode(kv: &SimSql, fixtures: &Fixtures) -> Result<u64, String> {
    let tools = nanocode::antigravity::host_tools(
        std::env::temp_dir(),
        std::env::temp_dir().join("nanocode-sim-agy-cm-img"),
        Arc::clone(&fixtures.files) as Arc<dyn FileHost>,
        Arc::new(NoShell),
        crate::context(),
    )
    .map_err(|e| format!("agy cm img host_tools: {e}"))?;
    let code = r#"print(tools.read_file(Path="/sim/valid.png"))
print(tools.read_file(Path="/sim/noext"))
print(tools.read_file(Path="/sim/valid.png", Detail="original"))
print(tools.read_file(Path="/sim/doc.pdf"))"#;
    let (bodies, results) = run_code_mode_turn(
        kv,
        tools,
        "agy cm img",
        code,
        "show images via python",
        "saw code mode images",
    )
    .await?;
    let payloads = results
        .into_iter()
        .map(|(_, value)| value)
        .collect::<Vec<_>>();
    verify_code_mode_bodies(&bodies, fixtures)?;
    verify_code_mode_event(&payloads, fixtures)?;
    verify_custom_read_schema()?;
    Ok(bodies.len() as u64)
}

fn verify_code_mode_event(results: &[Value], fixtures: &Fixtures) -> Result<(), String> {
    let top = results
        .iter()
        .filter(|event| event["tool"] == "python" && event.get("parent_call_id").is_none())
        .collect::<Vec<_>>();
    let [event] = top.as_slice() else {
        return Err(format!(
            "expected 1 python tool result event, got {}",
            top.len()
        ));
    };
    let image = json!({
        "type": "input_image",
        "image_url": format!("data:image/png;base64,{}", fixtures.png_b64),
        "detail": "auto",
    });
    let items = event["result"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let described = items
        .first()
        .is_some_and(|item| item["type"] == "input_text" && item["text"].is_string());
    let shown = items.get(1..).unwrap_or_default();
    let pdf = json!({
        "type": "input_file",
        "file_data": format!("data:application/pdf;base64,{}", fixtures.pdf_b64),
    });
    if !described
        || !matches!(shown, [first, second, third, file]
        if *first == image && *second == image && *third == image && *file == pdf)
    {
        return Err(format!(
            "agy cm img python event does not carry its inline images: {event}"
        ));
    }
    Ok(())
}

fn verify_code_mode_bodies(bodies: &[Value], fixtures: &Fixtures) -> Result<(), String> {
    if bodies.len() != 2 {
        return Err(format!(
            "agy cm img expected 2 requests, got {}",
            bodies.len()
        ));
    }
    let python_desc = bodies
        .first()
        .and_then(|body| body["tools"].as_array())
        .into_iter()
        .flatten()
        .flat_map(|t| t["functionDeclarations"].as_array().into_iter().flatten())
        .find(|decl| decl["name"].as_str() == Some("python"))
        .and_then(|decl| decl["description"].as_str())
        .unwrap_or_default();
    if !python_desc.contains("read_file") {
        return Err("agy python description missing read_file".to_owned());
    }
    let text = bodies
        .get(1)
        .and_then(|body| body.pointer("/contents/2/parts/0/functionResponse/response/output"))
        .and_then(Value::as_str)
        .ok_or("agy cm img missing output")?;
    if !text.contains("image/png")
        || text.contains(&fixtures.png_b64)
        || text.contains(&fixtures.pdf_b64)
    {
        return Err("nested media reads must return a summary without base64".into());
    }
    let fr_parts = bodies
        .get(1)
        .and_then(|body| body.pointer("/contents/2/parts/0/functionResponse/parts"))
        .and_then(Value::as_array)
        .ok_or("agy cm img missing functionResponse.parts")?;
    if fr_parts.len() != 4 {
        return Err(format!(
            "agy cm img expected 3 images and a nested pdf (antigravity_nested_pdf_hidden), got {} parts",
            fr_parts.len()
        ));
    }
    let pdf = &fr_parts[3]["inlineData"];
    if pdf["mimeType"].as_str() != Some("application/pdf")
        || pdf["data"].as_str() != Some(fixtures.pdf_b64.as_str())
    {
        return Err(format!("agy cm nested pdf mismatch: {}", fr_parts[3]));
    }
    for (idx, part) in fr_parts[..3].iter().enumerate() {
        let inline = &part["inlineData"];
        if inline["mimeType"].as_str() != Some("image/png")
            || inline["data"].as_str() != Some(fixtures.png_b64.as_str())
        {
            return Err(format!("agy cm img part[{idx}] mismatch: {part}"));
        }
    }
    Ok(())
}

fn verify_custom_read_schema() -> Result<(), String> {
    let custom_read = ToolDefinition::function(
        "read_file",
        "Custom lowercase path reader",
        json!({
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        }),
    );
    let custom_desc = nanocode_code_mode::code_mode_description::exec_description(
        &[custom_read],
        &[],
        false,
        true,
        false,
    );
    if custom_desc.contains("tools.read_file({ Path })") {
        return Err("non-Antigravity read_file schema falsely matched image_reader".to_owned());
    }
    Ok(())
}

const ATTACH: &str = "attach";

struct Attach {
    image_url: String,
    file_data: String,
    audio_b64: Option<String>,
    mixed_case_image_url: Option<String>,
}

impl nanocode::FunctionHandler for Attach {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let mut items = vec![
                json!({"type": "input_text", "text": "attached media"}),
                json!({"type": "input_image", "image_url": self.image_url, "detail": "auto"}),
                json!({"type": "input_file", "file_data": self.file_data}),
            ];
            if let Some(audio) = &self.audio_b64 {
                for prefix in ["data:audio/wav;base64", "DATA:audio/wav;BASE64"] {
                    let audio_url = format!("{prefix},{audio}");
                    items.push(json!({"type": "input_audio", "audio_url": audio_url}));
                }
            }
            if let Some(mixed_url) = &self.mixed_case_image_url {
                items
                    .push(json!({"type": "input_image", "image_url": mixed_url, "detail": "auto"}));
            }
            Ok(json!({"content": items}))
        })
    }
}

async fn run_inline(kv: &SimSql, fixtures: &Fixtures) -> Result<u64, String> {
    let png_b64 = &fixtures.large_png_b64;
    let pdf_b64 = &fixtures.large_pdf_b64;
    let tools = Tools::builder()
        .without_defaults()
        .tool(
            nanocode::FunctionTool::new(
                ATTACH,
                "Attach simulated media",
                json!({"type": "object", "properties": {}}),
                Arc::new(Attach {
                    image_url: format!("data:image/png;base64,{png_b64}"),
                    file_data: format!("data:application/pdf;base64,{pdf_b64}"),
                    audio_b64: None,
                    mixed_case_image_url: None,
                }),
            )
            .content_results(true),
        )
        .build()
        .map_err(|e| format!("agy inline tools: {e}"))?;
    let store = nanocode::session_store(kv.store()).map_err(|e| format!("session store: {e}"))?;
    let sender = ScriptedSender::new(vec![
        finish_chunk(
            vec![json!({"functionCall": {"name": ATTACH, "args": {}}})],
            Some("STOP"),
        ),
        stop_chunk("saw inline media"),
    ]);
    let runtime = Nanocode::builder(crate::context())
        .tools(tools)
        .durability(store)
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .google(test_harness(Arc::clone(&sender) as Arc<dyn Sender>, true))
        .for_backend::<Gemini>()
        .model("gemini-4-neon")
        .build()
        .map_err(|e| format!("agy inline runtime: {e}"))?;
    let (agent, mut events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|e| format!("agy inline spawn: {e}"))?;
    agent
        .prompt(PromptRequest::new("attach media"))
        .await
        .map_err(|e| format!("agy inline admit: {e}"))?
        .result()
        .await
        .map_err(|e| format!("agy inline turn: {e}"))?;
    let results = tool_results(&mut events);
    let bodies = sender.bodies.get();
    verify_inline(&results, &bodies, png_b64, pdf_b64)?;
    Ok(bodies.len() as u64)
}

fn verify_inline(
    results: &[Value],
    bodies: &[Value],
    png_b64: &str,
    pdf_b64: &str,
) -> Result<(), String> {
    let sent = bodies
        .get(1)
        .and_then(|body| body.pointer("/contents/2/parts/0/functionResponse/parts"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let whole = [("image/png", png_b64), ("application/pdf", pdf_b64)];
    let kept = sent.iter().zip(whole).all(|(part, (mime, data))| {
        part["inlineData"]["mimeType"] == mime && part["inlineData"]["data"] == data
    });
    if bodies.len() != 2 || sent.len() != whole.len() || !kept {
        return Err("agy inline model request lost its media parts".to_owned());
    }
    let [event] = results else {
        return Err(format!(
            "expected 1 inline tool result event, got {}",
            results.len()
        ));
    };
    let items = event["result"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let described = items.first().is_some_and(|item| {
        item["type"] == "input_text"
            && item["text"]
                .as_str()
                .is_some_and(|text| text.contains("attached media"))
    });
    let (png_bytes, pdf_bytes) = (png_b64.len(), pdf_b64.len());
    let image_url = format!("data:image/png;base64,[omitted base64: {png_bytes} bytes]");
    let file_data = format!("data:application/pdf;base64,[omitted base64: {pdf_bytes} bytes]");
    let redacted = [
        json!({
            "type": "input_image",
            "image_url": image_url,
            "detail": "auto",
            "encoded_bytes": png_bytes,
        }),
        json!({"type": "input_file", "file_data": file_data, "encoded_bytes": pdf_bytes}),
    ];
    if !described || items.get(1..) != Some(redacted.as_slice()) {
        return Err(format!(
            "inline tool result event is not redacted: {}",
            event["result"]
        ));
    }
    Ok(())
}

async fn run_nested_inline(kv: &SimSql, fixtures: &Fixtures) -> Result<u64, String> {
    let read_calls = run_nested_read_inline(kv, fixtures).await?;
    let mcp_calls = run_nested_mcp_inline(kv, fixtures).await?;
    Ok(read_calls + mcp_calls)
}

async fn run_nested_read_inline(kv: &SimSql, fixtures: &Fixtures) -> Result<u64, String> {
    let tools = nanocode::antigravity::host_tools(
        std::env::temp_dir(),
        std::env::temp_dir().join("nanocode-sim-agy-nested-img"),
        Arc::clone(&fixtures.files) as Arc<dyn FileHost>,
        Arc::new(NoShell),
        crate::context(),
    )
    .map_err(|e| format!("agy nested img host_tools: {e}"))?;
    let code = r#"print(tools.read_file(Path="/sim/large.png"))
print(tools.read_file(Path="/sim/large.pdf"))"#;
    let (bodies, results) = run_code_mode_turn(
        kv,
        tools,
        "agy nested img",
        code,
        "read large media via python",
        "saw nested inline media",
    )
    .await?;
    verify_nested_read_inline(&results, &bodies, fixtures)?;
    Ok(bodies.len() as u64)
}

fn nested_under_python<'a>(
    results: &'a [(AgentEvent, Value)],
    tool: &str,
) -> Result<Vec<&'a (AgentEvent, Value)>, String> {
    let python_call_id = results
        .iter()
        .find_map(|(_, value)| {
            (value["tool"] == "python" && value.get("parent_call_id").is_none())
                .then(|| value["call_id"].as_str())
                .flatten()
        })
        .ok_or_else(|| format!("missing top-level python ToolResult event for nested {tool}"))?;
    let nested = results
        .iter()
        .filter(|(_, value)| {
            value["tool"] == tool && value["parent_call_id"].as_str() == Some(python_call_id)
        })
        .collect::<Vec<_>>();
    for (_, value) in &nested {
        if value["status"].as_str() != Some("completed") || value.get("truncated").is_some() {
            return Err(format!(
                "nested {tool} event status/truncated mismatch: {value}"
            ));
        }
    }
    Ok(nested)
}

fn has_base64_leak(results: &[(AgentEvent, Value)], needles: &[&str]) -> bool {
    results.iter().any(|(event, _)| {
        let payload = event.payload.get();
        needles.iter().any(|needle| payload.contains(needle))
    })
}

fn verify_decoded_image(event: &AgentEvent, expected_url: &str) -> Result<(), String> {
    match event.data() {
        Ok(AgentEventData::Tool(ToolEvent::Result(decoded))) => {
            let ToolOutputBody::Content(items) = &decoded.result else {
                return Err(format!("decoded PNG result is not content: {decoded:?}"));
            };
            let decoded_url = items.get(1).and_then(|item| match item {
                ToolOutputContent::InputImage { image_url, .. } => Some(image_url.as_str()),
                _ => None,
            });
            if decoded_url != Some(expected_url) {
                return Err(format!("decoded PNG event URL mismatch: {decoded:?}"));
            }
            Ok(())
        }
        other => Err(format!(
            "failed to decode redacted nested PNG ToolResult event: {other:?}"
        )),
    }
}

fn verify_nested_read_model_parts(bodies: &[Value], fixtures: &Fixtures) -> Result<(), String> {
    let sent = bodies
        .get(1)
        .and_then(|body| body.pointer("/contents/2/parts/0/functionResponse/parts"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let whole = [
        ("image/png", fixtures.large_png_b64.as_str()),
        ("application/pdf", fixtures.large_pdf_b64.as_str()),
    ];
    let kept = sent.iter().zip(whole).all(|(part, (mime, data))| {
        part["inlineData"]["mimeType"] == mime && part["inlineData"]["data"] == data
    });
    if bodies.len() != 2 || sent.len() != whole.len() || !kept {
        return Err("agy nested inline model request lost its media parts".to_owned());
    }
    Ok(())
}

fn verify_nested_read_inline(
    results: &[(AgentEvent, Value)],
    bodies: &[Value],
    fixtures: &Fixtures,
) -> Result<(), String> {
    verify_nested_read_model_parts(bodies, fixtures)?;
    let nested = nested_under_python(results, "read_file")?;
    let [png, pdf] = nested.as_slice() else {
        return Err(format!("expected two nested reads, got {}", nested.len()));
    };
    for (event, mime) in [(png, "image/png"), (pdf, "application/pdf")] {
        let (raw, value) = event;
        if !value["result"]
            .as_str()
            .is_some_and(|text| text.contains(mime))
            || value["structured_result"] != value["result"]
            || !matches!(raw.data(), Ok(AgentEventData::Tool(ToolEvent::Result(_))))
        {
            return Err(format!(
                "nested {mime} event lacks its read summary: {value}"
            ));
        }
    }
    if has_base64_leak(
        results,
        &[
            fixtures.large_png_b64.as_str(),
            fixtures.large_pdf_b64.as_str(),
        ],
    ) {
        return Err("nested read_file tool result events leaked inline base64".to_owned());
    }
    Ok(())
}

async fn run_nested_mcp_inline(kv: &SimSql, fixtures: &Fixtures) -> Result<u64, String> {
    let tools = Tools::builder()
        .without_defaults()
        .tool(
            nanocode::FunctionTool::new(
                ATTACH,
                "Attach simulated media",
                json!({"type": "object", "properties": {}}),
                Arc::new(Attach {
                    image_url: format!("data:image/png;base64,{}", fixtures.large_png_b64),
                    file_data: format!(
                        "data:application/pdf;base64;charset=utf-8,{}",
                        fixtures.large_pdf_b64
                    ),
                    audio_b64: Some(fixtures.large_audio_b64.clone()),
                    mixed_case_image_url: Some(format!(
                        "DATA:image/png;BASE64,{}",
                        fixtures.large_png_b64
                    )),
                }),
            )
            .content_results(true),
        )
        .build()
        .map_err(|e| format!("agy nested mcp tools: {e}"))?;
    let (bodies, results) = run_code_mode_turn(
        kv,
        tools,
        "agy nested mcp",
        "tools.attach()",
        "attach mcp media via python",
        "saw nested mcp media",
    )
    .await?;
    verify_nested_mcp_inline(&results, fixtures)?;
    Ok(bodies.len() as u64)
}

fn verify_nested_mcp_structured(
    structured: &Value,
    audio_url: &str,
    png_bytes: usize,
    audio_bytes: usize,
) -> Result<(), String> {
    let mcp = structured["content"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mcp_image_ok = mcp.get(1).is_some_and(|block| {
        block["type"] == "image"
            && block["mimeType"] == "image/png"
            && block["data"] == format!("[omitted base64: {png_bytes} bytes]")
            && block["encoded_bytes"] == png_bytes
    });
    let mcp_audio_ok = mcp.get(3).is_some_and(|block| {
        block["type"] == "audio"
            && block["mimeType"] == "audio/wav"
            && block["data"] == format!("[omitted base64: {audio_bytes} bytes]")
            && block["encoded_bytes"] == audio_bytes
    });
    let mixed_fallback_ok = mcp.get(4).is_some_and(|block| {
        block["type"] == "text"
            && block["text"] == audio_url
            && block["encoded_bytes"] == audio_bytes
    });
    if !mcp_image_ok || mcp.get(5) != mcp.get(1) || !mcp_audio_ok || !mixed_fallback_ok {
        return Err(format!(
            "nested attach structured_result MCP media is not redacted: {structured}"
        ));
    }
    Ok(())
}

fn verify_nested_mcp_inline(
    results: &[(AgentEvent, Value)],
    fixtures: &Fixtures,
) -> Result<(), String> {
    let nested = nested_under_python(results, ATTACH)?;
    let [(event, value)] = nested.as_slice() else {
        return Err(format!(
            "expected 1 nested attach event, got {}",
            nested.len()
        ));
    };
    let png_bytes = fixtures.large_png_b64.len();
    let pdf_bytes = fixtures.large_pdf_b64.len();
    let audio_bytes = fixtures.large_audio_b64.len();
    let png_url = format!("data:image/png;base64,[omitted base64: {png_bytes} bytes]");
    let audio_url = format!("data:audio/wav;base64,[omitted base64: {audio_bytes} bytes]");
    let expected_result = [
        json!({
            "type": "input_image",
            "image_url": png_url,
            "detail": "auto",
            "encoded_bytes": png_bytes,
        }),
        json!({
            "type": "input_file",
            "file_data": format!("data:application/pdf;base64,[omitted base64: {pdf_bytes} bytes]"),
            "encoded_bytes": pdf_bytes,
        }),
        json!({
            "type": "input_audio",
            "audio_url": audio_url,
            "encoded_bytes": audio_bytes,
        }),
        json!({
            "type": "input_audio",
            "audio_url": audio_url,
            "encoded_bytes": audio_bytes,
        }),
        json!({
            "type": "input_image",
            "image_url": png_url,
            "detail": "auto",
            "encoded_bytes": png_bytes,
        }),
    ];
    let items = value["result"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    if items.get(1..) != Some(expected_result.as_slice()) {
        return Err(format!(
            "nested attach result is not redacted: {}",
            value["result"]
        ));
    }
    verify_decoded_image(event, &png_url)?;
    verify_nested_mcp_structured(
        &value["structured_result"],
        &audio_url,
        png_bytes,
        audio_bytes,
    )?;
    if !matches!(event.data(), Ok(AgentEventData::Tool(ToolEvent::Result(_)))) {
        return Err("failed to decode redacted nested attach ToolResult event".to_owned());
    }
    if has_base64_leak(
        results,
        &[
            fixtures.large_png_b64.as_str(),
            fixtures.large_pdf_b64.as_str(),
            fixtures.large_audio_b64.as_str(),
        ],
    ) {
        return Err("nested attach tool result events leaked inline base64".to_owned());
    }
    Ok(())
}

async fn run_all(kv: SimSql) -> Result<u64, String> {
    let fixtures = build_fixtures()?;
    let direct_calls = run_direct(&kv, &fixtures).await?;
    let code_mode_calls = run_code_mode(&kv, &fixtures).await?;
    let inline_calls = run_inline(&kv, &fixtures).await?;
    let nested_calls = run_nested_inline(&kv, &fixtures).await?;
    Ok(direct_calls + code_mode_calls + inline_calls + nested_calls)
}

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let kv = SimSql::open(seed ^ 0xa610_4e1a, &clock);
    let (ended, result) = epoch(seed, &clock, "antigravity read_file images", run_all(kv));
    match (ended, result) {
        (Ended::Finished, Some(Ok(calls))) => (calls, Vec::new()),
        (Ended::Finished, Some(Err(error))) => (0, vec![error]),
        (ended, _) => (
            0,
            vec![format!("antigravity read_file images ended {ended:?}")],
        ),
    }
}
