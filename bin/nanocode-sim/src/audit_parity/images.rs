use std::{path::Path, sync::Arc};

use nanocode_sys::base64::STANDARD;
use nanocode_tool_host::{
    ToolContext, ToolInput,
    contract::{ToolOutputBody, ToolOutputContent},
    image::{self, Encoding, Format, Image, ImageDetail, Pixels},
};
use serde_json::json;

use super::{BigOutputShell, ReadOnlyFiles};
use crate::rng::Rng;

pub(crate) fn png(width: u32) -> Vec<u8> {
    let pixels = Pixels::Rgb8(vec![225; width as usize * 16 * 3]);
    image::encode_png(&Image::new(width, 16, pixels).expect("solid RGB image"))
}

pub(super) fn url(width: u32) -> String {
    format!("data:image/png;base64,{}", STANDARD.encode(png(width)))
}

pub(super) fn inline_text() -> String {
    format!("<img src=\"data:image/png;base64,{}\">", "abcd".repeat(300))
}

pub(super) async fn check_nested(tool: Arc<dyn nanocode_tool_host::Tool>) -> Result<(), String> {
    let runtime =
        nanocode_tool_host::runtime::ToolRuntime::new("/workspace", vec![tool], crate::context());
    let context = ToolContext::new("m", "s", "cell/code-1", &[], usize::MAX);
    let mut reply = runtime
        .execute_nested_tool("img_tool", json!({}), context)
        .await;
    let ToolOutputBody::Content(parts) = &reply.output else {
        return Err(format!("nested image tool failed: {:?}", reply.output));
    };
    if !matches!(parts.as_slice(), [_, ToolOutputContent::InputText {text}, ToolOutputContent::InputImage {image_url,..}] if text == &inline_text() && image_url == &url(1568))
    {
        return Err("nested script lost inline text or received the unscaled image".into());
    }
    image::prepare_output_images(&mut reply.output).await;
    if matches!(&reply.output, ToolOutputBody::Content(parts) if parts.iter().any(|part| matches!(part, ToolOutputContent::InputText { text } if text == &inline_text())))
    {
        return Err("model received inline image data from script text".into());
    }
    Ok(())
}

fn formats(seed: u64) -> Result<(), String> {
    let small = Image::new(2, 1, Pixels::Rgb8(vec![0, 0, 0, 255, 255, 255])).ok_or("RGB shape")?;
    for format in [Format::Png, Format::Jpeg, Format::WebP] {
        let bytes = image::encode(Encoding {
            format,
            image: &small,
            quality: 90,
            exif: None,
            icc_profile: None,
        })?;
        let result =
            image::load_for_prompt_encoded(Path::new("small"), bytes.clone(), ImageDetail::High)?;
        if result.mime != format.mime_type() || *result.bytes != bytes {
            return Err(format!("small {format:?} was recoded"));
        }
    }
    let mut rng = Rng::derive(seed, "image-noise");
    let pixels = (0..1600 * 160)
        .flat_map(|_| {
            let [r, g, b, ..] = rng.draw().to_le_bytes();
            [r, g, b, 0]
        })
        .collect();
    let noisy = Image::new(1600, 160, Pixels::Rgba8(pixels)).ok_or("RGBA shape")?;
    let result = image::load_for_prompt_encoded(
        Path::new("noisy"),
        image::encode_png(&noisy),
        ImageDetail::High,
    )?;
    let white =
        Image::new(1568, 157, Pixels::Rgb8(vec![255; 1568 * 157 * 3])).ok_or("white shape")?;
    let expected = image::encode(Encoding {
        format: Format::Jpeg,
        image: &white,
        quality: 85,
        exif: None,
        icc_profile: None,
    })?;
    if result.mime != "image/jpeg" || *result.bytes != expected {
        return Err("large transparent PNG did not flatten onto white at JPEG quality 85".into());
    }
    Ok(())
}

pub(super) async fn check(seed: u64, original_by_default: bool) -> Result<(), String> {
    formats(seed)?;
    let data = STANDARD.encode(png(1600));
    for (hint, width) in [("auto", 1568), ("original", 1600)] {
        let block = json!({"type":"image", "data":data, "mimeType":"image/png", "_meta":{"codex/imageDetail":hint}});
        let out = nanocode_tool_runtime::mcp::value_output(
            &json!({"content":[block], "structuredContent":{"copy":block}}),
            "sim",
            "capture",
        );
        let expected = format!("data:image/png;base64,{}", STANDARD.encode(png(width)));
        if !matches!(&out.output, ToolOutputBody::Content(parts) if matches!(parts.as_slice(),[ToolOutputContent::InputImage {image_url,..}] if image_url == &expected))
            || out.structured_result().to_string().contains(&data)
        {
            return Err(format!("MCP {hint} image leaked or lost detail"));
        }
    }
    let files = Arc::new(ReadOnlyFiles);
    let shell = Arc::new(BigOutputShell);
    let readers = [
        (
            "Read",
            "file_path",
            nanocode::claude::host_file_tools("/".into(), files.clone(), crate::context()),
        ),
        (
            "view_image",
            "path",
            nanocode::codex_tools::host_file_tools("/".into(), files.clone()),
        ),
        (
            "read_file",
            "Path",
            nanocode::antigravity::host_tools(
                "/".into(),
                "/app".into(),
                files.clone(),
                shell.clone(),
                crate::context(),
            ),
        ),
        (
            "read",
            "path",
            nanocode_backend_pi_tools::host_tools("/".into(), files, shell, crate::context()),
        ),
    ];
    for (name, key, tools) in readers {
        let tools = tools.map_err(|error| error.to_string())?;
        let tool = tools
            .registered_tools()
            .find(|t| t.definition().name() == name)
            .ok_or(name)?;
        let field = if key == "Path" { "Detail" } else { "detail" };
        let definition = tool.definition();
        let schema = &definition.parameters().ok_or(name)?.as_value()["properties"][field];
        if schema["enum"] != json!(["high", "original"])
            || !definition.description().contains("1,568")
        {
            return Err(format!("{name} does not advertise image detail"));
        }
        for (path, value, width) in [
            ("/wide.png", None, 1568),
            ("/wide.png", Some("original"), 1600),
            ("/wide.png", Some("bad"), 0),
            ("/literal", Some("high"), 0),
            ("/document.pdf", Some("original"), 0),
        ] {
            let mut args = json!({(key): path});
            if let Some(detail) = value.or(original_by_default.then_some("original")) {
                args[field] = detail.into();
            }
            let input = serde_json::value::to_raw_value(&args).map_err(|e| e.to_string())?;
            let out = tool
                .execute(
                    ToolInput::Function(input),
                    ToolContext::new("model", "session", name, &[], usize::MAX),
                )
                .await
                .map_err(|e| e.to_string())?;
            if width == 0 && !out.success {
                continue;
            }
            let expected = format!(
                "data:image/png;base64,{}",
                STANDARD.encode(png(width.max(1)))
            );
            let wanted = if value.is_none() {
                ImageDetail::High
            } else {
                ImageDetail::Original
            };
            if width == 0
                || !out.success
                || !matches!(&out.output, ToolOutputBody::Content(parts) if parts.iter().any(|p| matches!(p,ToolOutputContent::InputImage {image_url,detail} if image_url == &expected && *detail == wanted)))
            {
                return Err(format!("{name} returned wrong image or detail for {args}"));
            }
            if name != "read_file" && !out.structured_result().to_string().contains(&expected) {
                return Err(format!(
                    "{name} structured image differs from the attachment"
                ));
            }
        }
    }
    Ok(())
}
