use super::*;
use crate::client::responses::{FunctionOutputContent, InputAudioFormat};

pub(super) trait MediaPart {
    fn audio(&mut self) -> Option<(&mut Box<str>, Option<&InputAudioFormat>)>;
    fn file(&mut self) -> Option<(&mut Box<str>, &mut Option<Box<str>>)>;
    fn omit(&mut self, notice: String);
}

macro_rules! media_part {
    ($part:ident) => {
        impl MediaPart for $part {
            fn audio(&mut self) -> Option<(&mut Box<str>, Option<&InputAudioFormat>)> {
                match self {
                    Self::InputAudio { audio_url, format } => Some((audio_url, format.as_ref())),
                    _ => None,
                }
            }

            fn file(&mut self) -> Option<(&mut Box<str>, &mut Option<Box<str>>)> {
                match self {
                    Self::InputFile {
                        file_data,
                        filename,
                        ..
                    } => Some((file_data, filename)),
                    _ => None,
                }
            }

            fn omit(&mut self, notice: String) {
                *self = Self::InputText {
                    text: notice.into(),
                };
            }
        }
    };
}

media_part!(ContentItem);
media_part!(FunctionOutputContent);

fn parts(items: &mut [ResponseItem]) -> Vec<&mut dyn MediaPart> {
    let mut parts: Vec<&mut dyn MediaPart> = Vec::new();
    for item in items {
        match item {
            ResponseItem::Message { content, .. } => {
                parts.extend(content.iter_mut().map(|part| part as &mut dyn MediaPart));
            }
            ResponseItem::FunctionCallOutput {
                output: FunctionOutputBody::Content(content),
                ..
            }
            | ResponseItem::CustomToolCallOutput {
                output: FunctionOutputBody::Content(content),
                ..
            } => parts.extend(content.iter_mut().map(|part| part as &mut dyn MediaPart)),
            _ => {}
        }
    }
    parts
}

pub(super) struct Normalized {
    pub(super) bytes: u64,
    pub(super) rewritten: bool,
}

pub(super) struct Media {
    pub(super) before: fn(&ResponseHistory, usize) -> (usize, Option<usize>),
    pub(super) holds: fn(&mut dyn MediaPart) -> bool,
    pub(super) normalize: fn(&mut dyn MediaPart) -> Option<std::result::Result<Normalized, String>>,
    pub(super) budget: u64,
    pub(super) unsupported: &'static str,
    pub(super) over_budget: &'static str,
    pub(super) rejected: &'static str,
}

impl Media {
    pub(super) fn evict(&self, history: &RequestHistory, supported: bool) -> RequestHistory {
        let full = history.full();
        let (_, Some(start)) = (self.before)(full, full.len()) else {
            return history.clone();
        };
        if !supported {
            return self.omit_from(history, start, self.unsupported, true);
        }
        let (sent_before, _) = (self.before)(full, history.incremental_start());
        let mut items: Vec<ResponseItem> = full.iter_from(start).cloned().collect();
        let mut changed = false;
        let mut sizes = Vec::new();
        let mut found = Vec::new();
        for part in parts(&mut items) {
            let bytes = match (self.normalize)(part) {
                None => continue,
                Some(Ok(normalized)) => {
                    changed |= normalized.rewritten;
                    normalized.bytes
                }
                Some(Err(notice)) => {
                    part.omit(notice);
                    changed = true;
                    0
                }
            };
            sizes.push(bytes);
            found.push(part);
        }
        let evicted = evicted_count(&sizes, self.budget);
        for (part, &bytes) in found.into_iter().zip(&sizes).take(evicted) {
            if bytes > 0 {
                part.omit(self.over_budget.to_owned());
                changed = true;
            }
        }
        if !changed {
            return history.clone();
        }
        let prefix = &sizes[..sent_before.min(sizes.len())];
        let continued = evicted_count(prefix, self.budget) == evicted;
        let mut sent = history.clone();
        sent.replace_from(start, items, continued);
        sent
    }

    pub(super) fn omit_rejected(&self, history: &RequestHistory) -> Option<RequestHistory> {
        let full = history.full();
        let start = (self.before)(full, full.len()).1?;
        Some(self.omit_from(history, start, self.rejected, false))
    }

    fn omit_from(
        &self,
        history: &RequestHistory,
        start: usize,
        notice: &str,
        continued: bool,
    ) -> RequestHistory {
        let mut items: Vec<ResponseItem> = history.full().iter_from(start).cloned().collect();
        for part in parts(&mut items) {
            if (self.holds)(part) {
                part.omit(notice.to_owned());
            }
        }
        let mut sent = history.clone();
        sent.replace_from(start, items, continued);
        sent
    }
}

pub(super) fn evicted_count(sizes: &[u64], budget: u64) -> usize {
    let mut total = 0u64;
    for (reverse_index, &size) in sizes.iter().rev().enumerate() {
        if size == 0 {
            continue;
        }
        let next = total.saturating_add(size);
        if next > budget {
            return sizes.len() - reverse_index;
        }
        total = next;
    }
    0
}

const AUDIO: Media = Media {
    before: ResponseHistory::audio_before,
    holds: |part| part.audio().is_some(),
    normalize: |part| {
        let (url, format) = part.audio()?;
        Some(
            nanocode_audio::validate_audio_data_url(url, format)
                .map(|info| {
                    let canonical =
                        nanocode_audio::canonicalize_audio_data_url(url, info.media_type);
                    let rewritten = canonical.is_some();
                    if let Some(canonical) = canonical {
                        *url = canonical.into_boxed_str();
                    }
                    Normalized {
                        bytes: info.decoded_bytes,
                        rewritten,
                    }
                })
                .map_err(|error| format!("[audio omitted: {error}]")),
        )
    },
    budget: nanocode_audio::MAX_AUDIO_DECODED_BYTES,
    unsupported: "[audio omitted: model does not support audio input]",
    over_budget: "[audio omitted to stay within the 64 MiB per-request decoded audio limit]",
    rejected: "[audio omitted after the provider rejected its data]",
};

pub(super) fn evict_audio(history: &RequestHistory, config: &ModelConfig) -> RequestHistory {
    AUDIO.evict(history, config.supports_audio_input())
}

pub(super) fn omit_audio(history: &RequestHistory) -> Option<RequestHistory> {
    AUDIO.omit_rejected(history)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::responses::{ContentItem, FunctionOutputBody, MessageRole};

    fn make_wav_data_url(sample_rate: u32, channels: u16, frames: u32) -> String {
        let block_align = channels * 2;
        let data_len = frames * u32::from(block_align);
        let byte_rate = sample_rate * u32::from(block_align);
        let riff_len = 36 + data_len;
        let mut out = Vec::with_capacity((8 + riff_len) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out.resize(out.len() + data_len as usize, 0);
        let mut url = String::from("data:audio/wav;base64,");
        nanocode_sys::base64::STANDARD.encode_string(&out, &mut url);
        url
    }

    fn make_mp3_data_url(frame_count: usize) -> String {
        // MPEG1 Layer III, 48kHz stereo, 128 kbps -> 384 B/frame, 1152 samples/frame (24ms/frame)
        let header = [0xffu8, 0xfb, (9u8 << 4) | (1u8 << 2), 0x00];
        let frame_len = 384usize;
        let mut out = Vec::with_capacity(frame_len * frame_count);
        for _ in 0..frame_count {
            out.extend_from_slice(&header);
            out.resize(out.len() + frame_len - 4, 0);
        }
        let mut url = String::from("data:audio/mpeg;base64,");
        nanocode_sys::base64::STANDARD.encode_string(&out, &mut url);
        url
    }

    #[test]
    fn non_audio_model_omits_audio_while_astra_forwards_valid_audio() {
        let wav_url = make_wav_data_url(16_000, 1, 16_000);
        let call: ResponseItem = serde_json::from_value(serde_json::json!({
            "type": "function_call",
            "name": "view_audio",
            "arguments": "{\"path\":\"clip.wav\"}",
            "call_id": "call_1"
        }))
        .unwrap();
        let managed = ManagedSessionState::new(vec![
            call,
            ResponseItem::function_call_output(
                "call_1".to_owned(),
                FunctionOutputBody::Content(vec![FunctionOutputContent::InputAudio {
                    audio_url: wav_url.into_boxed_str(),
                    format: None,
                }]),
            ),
        ]);
        let history = managed.generation_request();

        assert!(Model::Astra63.supports_audio_input());
        assert!(!Model::Astra62.supports_audio_input());
        assert!(!Model::Sol62.supports_audio_input());

        let sol_cfg = ModelConfig::for_sim(Model::Sol62);
        assert!(!sol_cfg.supports_audio_input());
        let sol_sent = evict_audio(&history, &sol_cfg);
        assert_eq!(sol_sent.full().audio_before(sol_sent.full().len()).0, 0);

        let astra_cfg = ModelConfig::for_sim(Model::Astra63);
        assert!(astra_cfg.supports_audio_input());
        let astra_sent = evict_audio(&history, &astra_cfg);
        assert_eq!(astra_sent.full().audio_before(astra_sent.full().len()).0, 1);

        let mut gateway_cfg = ModelConfig::for_sim(Model::Astra63);
        gateway_cfg.chat_gateway = Some(std::sync::Arc::new(
            crate::client::transport::ChatGateway::openrouter(),
        ));
        assert!(!gateway_cfg.supports_audio_input());
        let gw_sent = evict_audio(&history, &gateway_cfg);
        assert_eq!(gw_sent.full().audio_before(gw_sent.full().len()).0, 0);
    }

    #[test]
    fn input_audio_format_serde_and_preview_masking_round_trip() {
        use nanocode_types::preview::{EventBody, EventOutput, event_value};
        use nanocode_types::tools::{ToolOutputBody, ToolOutputContent};

        let pcm_url = "data:audio/pcm;base64,AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let item = ToolOutputContent::InputAudio {
            audio_url: pcm_url.to_owned(),
            format: Some(InputAudioFormat::pcm(24_000)),
        };
        let encoded = serde_json::to_value(&item).unwrap();
        assert_eq!(encoded["type"], "input_audio");
        assert_eq!(encoded["format"]["type"], "audio/pcm");
        assert_eq!(encoded["format"]["sample_rate"], 24_000);
        let decoded: ToolOutputContent = serde_json::from_value(encoded).unwrap();
        assert!(matches!(
            decoded,
            ToolOutputContent::InputAudio {
                ref audio_url,
                format: Some(ref fmt),
            } if audio_url == pcm_url && &*fmt.media_type == "audio/pcm" && fmt.sample_rate == 24_000
        ));

        let legacy: ToolOutputContent = serde_json::from_value(serde_json::json!({
            "type": "input_audio",
            "audio_url": "data:audio/wav;base64,AAAA"
        }))
        .unwrap();
        assert!(matches!(
            legacy,
            ToolOutputContent::InputAudio { format: None, .. }
        ));

        let body = ToolOutputBody::Content(vec![item]);
        let structured = serde_json::json!({
            "nested": { "audio_url": pcm_url }
        });
        let event = EventOutput::for_tool("python", &body, &structured, None);
        let EventBody::Content(parts) = event.result else {
            panic!("expected content event body");
        };
        assert!(
            parts[0]["audio_url"]
                .as_str()
                .unwrap()
                .contains("[omitted base64:")
        );
        assert_eq!(parts[0]["format"]["sample_rate"], 24_000);
        let masked_val = event_value(&structured, false);
        assert!(
            masked_val["nested"]["audio_url"]
                .as_str()
                .unwrap()
                .contains("[omitted base64:")
        );
    }

    #[test]
    fn invalid_audio_request_repairs_session_history() {
        use crate::client::__private::RejectedRequestRepair;

        let err = ResponsesError::api_event(
            r#"{"type":"error","error":{"type":"invalid_request_error","code":"audio_too_large","message":"audio too large"}}"#
                .to_owned(),
        );
        assert!(matches!(err, ResponsesError::InvalidAudioRequest { .. }));
        let repair = RejectedRequestRepair::for_error(&err);
        assert!(repair.replace_audio);
        assert!(!repair.replace_images);

        let wav_url = make_wav_data_url(16_000, 1, 16_000);
        let mut managed = ManagedSessionState::new(vec![ResponseItem::message(
            MessageRole::User,
            [ContentItem::input_audio(wav_url)],
        )]);
        assert!(managed.repair_rejected_request(repair));
        let repaired = managed.generation_request();
        assert_eq!(repaired.full().audio_before(repaired.full().len()).0, 0);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn view_audio_executes_wav_and_pcm_and_prepares_local_user_audio() {
        use nanocode_types::tools::{ToolOutputBody, ToolOutputContent};
        use nanocode_types::{PromptInput, UserInput};

        let dir = std::env::temp_dir().join(format!("nanocode-audio-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav_path = dir.join("clip.wav");
        let pcm_path = dir.join("clip.pcm");

        // Build 1.0s 16kHz mono 16-bit WAV
        let data_len = 32_000u32;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(&32_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.resize(wav.len() + data_len as usize, 0);
        std::fs::write(&wav_path, &wav).unwrap();
        std::fs::write(&pcm_path, vec![0u8; 48_000]).unwrap();

        let ctx = std::sync::Arc::new(nanocode_home::SessionContext::new(
            dir.clone(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        ));
        let runtime = crate::builtin_tools::workspace_runtime::WorkspaceToolRuntime::new(
            dir.clone(),
            &nanocode_home::SessionEnvironment::root("test"),
            ctx,
        );
        let json_input = |value: serde_json::Value| {
            ToolInput::Function(serde_json::value::to_raw_value(&value).unwrap())
        };
        let tool_ctx =
            || ToolContext::new("gpt-6.3-astra", "s", "c", &[], DEFAULT_TOOL_OUTPUT_TOKENS);

        let rt = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let wav_out = runtime
                .execute_tool(
                    "view_audio",
                    json_input(serde_json::json!({ "path": "clip.wav" })),
                    tool_ctx(),
                )
                .await;
            assert!(wav_out.success);
            assert!(
                wav_out
                    .event_text
                    .as_deref()
                    .is_some_and(|t| t.contains("audio/wav"))
            );
            let meta = wav_out.structured_result();
            assert_eq!(meta["media_type"], "audio/wav");
            assert!(meta.get("audio_url").is_none());
            assert!(matches!(
                &wav_out.output,
                ToolOutputBody::Content(items)
                    if matches!(&items[0], ToolOutputContent::InputAudio { format: None, .. })
            ));

            let pcm_out = runtime
                .execute_tool(
                    "view_audio",
                    json_input(serde_json::json!({ "path": "clip.pcm", "sample_rate": 24_000 })),
                    tool_ctx(),
                )
                .await;
            assert!(pcm_out.success);
            assert!(matches!(
                &pcm_out.output,
                ToolOutputBody::Content(items)
                    if matches!(
                        &items[0],
                        ToolOutputContent::InputAudio {
                            format: Some(fmt),
                            ..
                        } if &*fmt.media_type == "audio/pcm" && fmt.sample_rate == 24_000
                    )
            ));

            let bad_wav = runtime
                .execute_tool(
                    "view_audio",
                    json_input(serde_json::json!({ "path": "clip.wav", "sample_rate": 16_000 })),
                    tool_ctx(),
                )
                .await;
            assert!(!bad_wav.success);

            let prepared = nanocode_image::prepare_user_input(&PromptInput::Content(vec![
                UserInput::LocalAudio {
                    path: wav_path.clone(),
                },
            ]))
            .await;
            assert!(matches!(
                &prepared[0],
                ContentItem::InputAudio { format: None, .. }
            ));

            let mut exec_ctx = nanocode_home::SessionContext::from_process_env(
                dir.clone(),
                nanocode_home::SessionSettings::default(),
                nanocode_home::SessionShell::Disabled,
                Some(std::sync::Arc::new(|_, _| Ok(()))),
            );
            exec_ctx.pyrepl =
                nanocode_code_mode::code_mode::pyrepl::discover_pyrepl_bin(&exec_ctx.environment)
                    .map(|executable| nanocode_home::Python {
                        worker: nanocode_home::PythonWorker {
                            executable,
                            arguments: Vec::new(),
                            lease: nanocode_home::PythonLease::Session,
                        },
                        host: std::sync::Arc::new(nanocode_process::NativePythonHost),
                    });
            let exec_rt = crate::builtin_tools::tool_runtime(
                &dir,
                &ModelConfig::for_sim(Model::Astra63),
                &nanocode_tool_host::Tools::default(),
                std::sync::Arc::new(exec_ctx),
            );
            let script = "tools.view_audio(path='clip.wav')\ntools.view_audio(path='clip.pcm', sample_rate=24000)\n";
            let exec_out = exec_rt
                .execute_code(script, tool_ctx())
                .await
                .expect("python tools.view_audio succeeds");
            assert!(exec_out.success, "exec failed: {:?}", exec_out.output);
            let forwarded = crate::model::input::function_output(exec_out.output);
            let FunctionOutputBody::Content(items) = forwarded else {
                panic!("expected content body from exec audio() helper");
            };
            assert!(items.iter().any(|p| matches!(
                p,
                FunctionOutputContent::InputAudio { format: None, .. }
            )));
            assert!(items.iter().any(|p| matches!(
                p,
                FunctionOutputContent::InputAudio {
                    format: Some(fmt),
                    ..
                } if &*fmt.media_type == "audio/pcm" && fmt.sample_rate == 24_000
            )));
        });

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn view_audio_visibility_gated_by_model_and_gateway_on_local_and_policy() {
        use crate::builtin_tools::{code_mode_policy, tool_runtime};

        let ctx = std::sync::Arc::new(nanocode_home::SessionContext::new(
            std::env::temp_dir(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        ));
        let astra = ModelConfig::for_sim(Model::Astra63);
        let sol = ModelConfig::for_sim(Model::Sol62);
        let astra_rt = tool_runtime(
            std::path::Path::new("."),
            &astra,
            &nanocode_tool_host::Tools::default(),
            std::sync::Arc::clone(&ctx),
        );
        let sol_rt = tool_runtime(
            std::path::Path::new("."),
            &sol,
            &nanocode_tool_host::Tools::default(),
            ctx,
        );
        let astra_desc =
            serde_json::to_string(&crate::__private::model_contract(&astra_rt, "s").0).unwrap();
        let sol_desc =
            serde_json::to_string(&crate::__private::model_contract(&sol_rt, "s").0).unwrap();
        assert!(astra_desc.contains("view_audio"));
        assert!(!sol_desc.contains("view_audio"));
        assert!(code_mode_policy::audio_hidden_policy().hidden_host_tool("view_audio"));
        assert!(!code_mode_policy::audio_hidden_policy().hidden_host_tool("view_image"));
    }

    #[test]
    fn invalid_audio_from_mcp_or_user_is_replaced_with_notice() {
        let managed = ManagedSessionState::new(vec![ResponseItem::message(
            MessageRole::User,
            [ContentItem::InputAudio {
                audio_url: "data:audio/wav;base64,not-valid-wav".into(),
                format: None,
            }],
        )]);
        let history = managed.generation_request();
        let astra_cfg = ModelConfig::for_sim(Model::Astra63);
        let sent = evict_audio(&history, &astra_cfg);
        assert_eq!(sent.full().audio_before(sent.full().len()).0, 0);
        let ResponseItem::Message { content, .. } = sent.full().get(0).unwrap() else {
            panic!("expected message");
        };
        assert!(matches!(
            &content[0],
            ContentItem::InputText { text } if text.starts_with("[audio omitted:")
        ));
    }

    #[test]
    fn evicts_oldest_audio_above_64_mib_and_resumes_continuation_next_turn() {
        // Each MP3 clip: 8000 frames * 1152 / 48000 = 192s stereo 48kHz -> ~36.86 MiB decoded
        // Two clips = ~73.7 MiB > 64 MiB -> oldest evicted on turn 2, continuation resumes on turn 3
        let big_mp3 = make_mp3_data_url(8_000);
        let mut managed = ManagedSessionState::new(vec![ResponseItem::message(
            MessageRole::User,
            [ContentItem::InputAudio {
                audio_url: big_mp3.clone().into_boxed_str(),
                format: None,
            }],
        )]);
        let first = managed.generation_request();
        managed
            .complete_generation(
                first,
                Some("resp_1".to_owned()),
                vec![ResponseItem::message(
                    MessageRole::Assistant,
                    [ContentItem::output_text("heard clip 1")],
                )],
                None,
                true,
            )
            .unwrap();
        managed.commit().unwrap();

        // Turn 2: add second ~36.86 MiB clip -> evicts clip 1 and breaks continuation once
        managed.append([ResponseItem::message(
            MessageRole::User,
            [ContentItem::InputAudio {
                audio_url: big_mp3.into_boxed_str(),
                format: None,
            }],
        )]);
        let turn2 = managed.generation_request();
        let astra_cfg = ModelConfig::for_sim(Model::Astra63);
        let sent2 = evict_audio(&turn2, &astra_cfg);
        assert_eq!(sent2.full().audio_before(sent2.full().len()).0, 1);
        assert_eq!(sent2.previous_response_id(), None);
        assert_eq!(sent2.incremental_start(), 0);

        // Complete turn 2 and start turn 3 with text only -> evicted count unchanged, continuation resumes!
        managed
            .complete_generation(
                turn2,
                Some("resp_2".to_owned()),
                vec![ResponseItem::message(
                    MessageRole::Assistant,
                    [ContentItem::output_text("heard clip 2")],
                )],
                None,
                true,
            )
            .unwrap();
        managed.commit().unwrap();
        managed.append([ResponseItem::message(
            MessageRole::User,
            [ContentItem::input_text("follow up")],
        )]);
        let turn3 = managed.generation_request();
        let sent3 = evict_audio(&turn3, &astra_cfg);
        assert_eq!(sent3.full().audio_before(sent3.full().len()).0, 1);
        assert_eq!(sent3.previous_response_id(), Some("resp_2"));
        assert!(sent3.incremental_start() > 0);
    }
}
