use std::path::{Path, PathBuf};

use nanocode_durability::MemoryBlobStore;
use nanocode_http::layer::{BoxFuture, Error as HttpError, Request, Response, Sender};
use nanocode_http::types::StatusCode;
use nanocode_process_contracts::{FileHost, ProcessFuture};
use nanocode_tool_host::ToolDefinition;
use nanocode_tool_host::image::{
    Encoding, Format, Image, ImageHistory, Pixels, encode, encode_png,
};

use super::*;
use nanocode_agent_core::events::AgentEventKind;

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
    files: Arc<ImageFiles>,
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
    Ok(Fixtures {
        png_b64: nanocode_sys::base64::STANDARD.encode(&png),
        jpeg_b64: nanocode_sys::base64::STANDARD.encode(&jpeg),
        webp_b64: nanocode_sys::base64::STANDARD.encode(&webp),
        pdf_b64: nanocode_sys::base64::STANDARD.encode(pdf),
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
    while let Some(event) = events.try_recv() {
        if event.kind == AgentEventKind::ToolResult
            && [&fixtures.png_b64, &fixtures.jpeg_b64, &fixtures.pdf_b64]
                .iter()
                .any(|data| event.payload.get().contains(data.as_str()))
        {
            return Err("a direct read_file event holds the media bytes".to_owned());
        }
    }
    verify_direct_checkpoint_and_resume(&runtime, &agent, &blobs, &sender, fixtures).await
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

async fn run_code_mode(kv: &SimSql, fixtures: &Fixtures) -> Result<u64, String> {
    let tools = nanocode::antigravity::host_tools(
        std::env::temp_dir(),
        std::env::temp_dir().join("nanocode-sim-agy-cm-img"),
        Arc::clone(&fixtures.files) as Arc<dyn FileHost>,
        Arc::new(NoShell),
        crate::context(),
    )
    .map_err(|e| format!("agy cm img host_tools: {e}"))?;
    let store = nanocode::session_store(kv.store()).map_err(|e| format!("session store: {e}"))?;
    let code = r#"print(tools.read_file(Path="/sim/valid.png"))
print(tools.read_file(Path="/sim/noext"))
print(tools.read_file(Path="/sim/valid.png", Detail="original"))
print(tools.read_file(Path="/sim/doc.pdf"))"#;
    let sender = ScriptedSender::new(vec![
        finish_chunk(
            vec![json!({"functionCall": {"name": "python", "args": {"code": code}}})],
            Some("STOP"),
        ),
        stop_chunk("saw code mode images"),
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
        .map_err(|e| format!("agy cm img runtime: {e}"))?;
    let (agent, _events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|e| format!("agy cm img spawn: {e}"))?;
    agent
        .prompt(PromptRequest::new("show images via python"))
        .await
        .map_err(|e| format!("agy cm img admit: {e}"))?
        .result()
        .await
        .map_err(|e| format!("agy cm img turn: {e}"))?;
    let bodies = sender.bodies.get();
    verify_code_mode_bodies(&bodies, fixtures)?;
    verify_custom_read_schema()?;
    Ok(bodies.len() as u64)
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

async fn run_all(kv: SimSql) -> Result<u64, String> {
    let fixtures = build_fixtures()?;
    let direct_calls = run_direct(&kv, &fixtures).await?;
    let code_mode_calls = run_code_mode(&kv, &fixtures).await?;
    Ok(direct_calls + code_mode_calls)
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
