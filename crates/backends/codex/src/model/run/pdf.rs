use super::*;
use crate::client::responses::FunctionOutputContent;

enum FileRewrite {
    Omit(String),
    Normalize {
        file_data: Option<Box<str>>,
        filename: Option<Box<str>>,
    },
}

fn file_items(item: &ResponseItem) -> Vec<(&str, Option<&str>)> {
    match item {
        ResponseItem::Message { content, .. } => content
            .iter()
            .filter_map(|part| match part {
                ContentItem::InputFile {
                    file_data,
                    filename,
                    ..
                } => Some((&**file_data, filename.as_deref())),
                _ => None,
            })
            .collect(),
        ResponseItem::FunctionCallOutput {
            output: FunctionOutputBody::Content(content),
            ..
        }
        | ResponseItem::CustomToolCallOutput {
            output: FunctionOutputBody::Content(content),
            ..
        } => content
            .iter()
            .filter_map(|part| match part {
                FunctionOutputContent::InputFile {
                    file_data,
                    filename,
                    ..
                } => Some((&**file_data, filename.as_deref())),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn rewrite_files(item: &mut ResponseItem, mut replace: impl FnMut(&str) -> Option<FileRewrite>) {
    match item {
        ResponseItem::Message { content, .. } => {
            for part in content {
                let replacement = match part {
                    ContentItem::InputFile { file_data, .. } => replace(file_data),
                    _ => continue,
                };
                match (replacement, part) {
                    (Some(FileRewrite::Omit(text)), part) => {
                        *part = ContentItem::InputText { text: text.into() };
                    }
                    (
                        Some(FileRewrite::Normalize {
                            file_data: next_url,
                            filename: next_name,
                        }),
                        ContentItem::InputFile {
                            file_data,
                            filename,
                            ..
                        },
                    ) => {
                        if let Some(url) = next_url {
                            *file_data = url;
                        }
                        if let Some(name) = next_name {
                            *filename = Some(name);
                        }
                    }
                    _ => {}
                }
            }
        }
        ResponseItem::FunctionCallOutput {
            output: FunctionOutputBody::Content(content),
            ..
        }
        | ResponseItem::CustomToolCallOutput {
            output: FunctionOutputBody::Content(content),
            ..
        } => {
            for part in content {
                let replacement = match part {
                    FunctionOutputContent::InputFile { file_data, .. } => replace(file_data),
                    _ => continue,
                };
                match (replacement, part) {
                    (Some(FileRewrite::Omit(text)), part) => {
                        *part = FunctionOutputContent::InputText { text: text.into() };
                    }
                    (
                        Some(FileRewrite::Normalize {
                            file_data: next_url,
                            filename: next_name,
                        }),
                        FunctionOutputContent::InputFile {
                            file_data,
                            filename,
                            ..
                        },
                    ) => {
                        if let Some(url) = next_url {
                            *file_data = url;
                        }
                        if let Some(name) = next_name {
                            *filename = Some(name);
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn evicted_file_count(raw_sizes: &[u64], budget: u64) -> usize {
    let mut total = 0u64;
    for (reverse_index, &size) in raw_sizes.iter().rev().enumerate() {
        if size == 0 {
            continue;
        }
        let next = total.saturating_add(size);
        if next > budget {
            return raw_sizes.len() - reverse_index;
        }
        total = next;
    }
    0
}

pub(super) fn evict_files(history: &RequestHistory, config: &ModelConfig) -> RequestHistory {
    let full = history.full();
    let (_, Some(start)) = full.files_before(full.len()) else {
        return history.clone();
    };
    let (sent_before, _) = full.files_before(history.incremental_start());

    if !config.supports_pdf_input() && !crate::sim::mutated(crate::sim::Mutation::InputFileUngated)
    {
        let replacement = full
            .iter_from(start)
            .cloned()
            .map(|mut item| {
                rewrite_files(&mut item, |_| {
                    Some(FileRewrite::Omit(
                        "[document omitted: model or gateway does not support inline file input]"
                            .to_owned(),
                    ))
                });
                item
            })
            .collect();
        let mut sent = history.clone();
        sent.replace_from(start, replacement, true);
        return sent;
    }

    let mut validated: Vec<(u64, Option<FileRewrite>)> = full
        .iter_from(start)
        .flat_map(file_items)
        .map(
            |(url, filename)| match nanocode_image::pdf::validate_pdf_data_url(url) {
                Ok(info) => {
                    let canonical_url = nanocode_image::pdf::canonicalize_pdf_data_url(url)
                        .map(String::into_boxed_str);
                    let desired_filename = filename.map_or_else(
                        || nanocode_image::pdf::DEFAULT_PDF_FILENAME.to_owned(),
                        nanocode_image::pdf::sanitize_pdf_filename,
                    );
                    let normalized_filename = (filename != Some(desired_filename.as_str()))
                        .then(|| desired_filename.into_boxed_str());
                    let rewrite = (canonical_url.is_some() || normalized_filename.is_some())
                        .then_some(FileRewrite::Normalize {
                            file_data: canonical_url,
                            filename: normalized_filename,
                        });
                    (info.raw_bytes, rewrite)
                }
                Err(error) => (
                    0,
                    Some(FileRewrite::Omit(format!("[document omitted: {error}]"))),
                ),
            },
        )
        .collect();
    let raw_sizes: Vec<u64> = validated.iter().map(|(bytes, _)| *bytes).collect();
    let evicted = evicted_file_count(&raw_sizes, nanocode_image::pdf::MAX_REQUEST_PDF_BYTES);

    let mut ordinal = 0usize;
    let mut changed = false;
    let replacement = full
        .iter_from(start)
        .cloned()
        .map(|mut item| {
            rewrite_files(&mut item, |_| {
                ordinal += 1;
                let entry = &mut validated[ordinal - 1];
                let rewrite = if entry.0 > 0 && ordinal <= evicted {
                    Some(FileRewrite::Omit(
                        "[document omitted to stay within the 50 MiB per-request file limit]"
                            .to_owned(),
                    ))
                } else {
                    entry.1.take()
                };
                changed |= rewrite.is_some();
                rewrite
            });
            item
        })
        .collect();

    if !changed {
        return history.clone();
    }
    let prefix_len = sent_before.min(raw_sizes.len());
    let continued = evicted_file_count(
        &raw_sizes[..prefix_len],
        nanocode_image::pdf::MAX_REQUEST_PDF_BYTES,
    ) == evicted;
    let mut sent = history.clone();
    sent.replace_from(start, replacement, continued);
    sent
}

pub(super) fn omit_files(history: &RequestHistory) -> Option<RequestHistory> {
    let full = history.full();
    let start = full.files_before(full.len()).1?;
    let replacement = full
        .iter_from(start)
        .cloned()
        .map(|mut item| {
            rewrite_files(&mut item, |_| {
                Some(FileRewrite::Omit(
                    "[document omitted after the provider rejected its data]".to_owned(),
                ))
            });
            item
        })
        .collect();
    let mut sent = history.clone();
    sent.replace_from(start, replacement, false);
    Some(sent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::Model;
    use nanocode_backend_codex_tools::code_mode_policy;
    use nanocode_sys::base64::STANDARD;

    const MINIMAL_PDF: &[u8] = b"%PDF-1.4\n1 0 obj\n<< /Type /Page >>\nendobj\n%%EOF\n";

    fn minimal_pdf_data_url(mime: &str) -> String {
        let mut encoded = String::new();
        STANDARD.encode_string(MINIMAL_PDF, &mut encoded);
        format!("data:{mime};base64,{encoded}")
    }

    #[test]
    fn capability_gates_pdf_for_astra_without_chat_gateway() {
        assert!(Model::Astra63.supports_pdf_input());
        assert!(!Model::Astra62.supports_pdf_input());
        assert!(!Model::Sol62.supports_pdf_input());
        assert!(!Model::Glm53.supports_pdf_input());
        assert!(!Model::Custom(nanocode_types::CustomModel::new("custom")).supports_pdf_input());

        let astra = ModelConfig::for_sim(Model::Astra63);
        assert!(astra.supports_pdf_input());

        let mut gateway = ModelConfig::for_sim(Model::Astra63);
        gateway.chat_gateway = Some(std::sync::Arc::new(
            crate::client::transport::ChatGateway::openrouter(),
        ));
        assert!(!gateway.supports_pdf_input());

        assert!(code_mode_policy::pdf_hidden_policy().hidden_host_tool("view_pdf"));
        assert!(!code_mode_policy::pdf_hidden_policy().hidden_host_tool("view_image"));
    }

    #[test]
    fn evict_files_canonicalizes_valid_and_omits_invalid_or_unsupported() {
        let valid_alias = minimal_pdf_data_url("application/x-pdf");
        let invalid = "data:text/plain;base64,SGVsbG8=";
        let call: ResponseItem = serde_json::from_value(serde_json::json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": "view_pdf",
            "arguments": "{}"
        }))
        .unwrap();
        let managed = ManagedSessionState::new(vec![
            ResponseItem::message(
                crate::client::responses::MessageRole::User,
                [ContentItem::input_file(
                    valid_alias,
                    Some("spec.pdf".into()),
                    Some(nanocode_types::FileDetail::High),
                )],
            ),
            call,
            ResponseItem::function_call_output(
                "call_1".to_owned(),
                FunctionOutputBody::Content(vec![FunctionOutputContent::InputFile {
                    file_data: invalid.into(),
                    filename: Some("bad.txt".into()),
                    detail: None,
                }]),
            ),
        ]);
        let history = managed.generation_request();

        let astra = ModelConfig::for_sim(Model::Astra63);
        let sent = evict_files(&history, &astra);
        let sent_items: Vec<_> = sent.full().iter_from(0).collect();
        match sent_items[0] {
            ResponseItem::Message { content, .. } => match &content[0] {
                ContentItem::InputFile {
                    file_data,
                    filename,
                    detail,
                } => {
                    assert!(file_data.starts_with("data:application/pdf;base64,"));
                    assert_eq!(filename.as_deref(), Some("spec.pdf"));
                    assert_eq!(*detail, Some(nanocode_types::FileDetail::High));
                }
                other => panic!("expected canonical InputFile, got {other:?}"),
            },
            other => panic!("expected message, got {other:?}"),
        }
        match sent_items[2] {
            ResponseItem::FunctionCallOutput {
                output: FunctionOutputBody::Content(parts),
                ..
            } => match &parts[0] {
                FunctionOutputContent::InputText { text } => {
                    assert!(text.contains("[document omitted:"));
                }
                other => panic!("expected omission notice for invalid file, got {other:?}"),
            },
            other => panic!("expected function output, got {other:?}"),
        }

        let glm = ModelConfig::for_sim(Model::Glm53);
        let omitted = evict_files(&history, &glm);
        assert_eq!(omitted.full().files_before(omitted.full().len()).0, 0);
    }

    #[test]
    fn evicted_file_count_keeps_newest_within_budget() {
        let budget = 50 * 1024 * 1024;
        let sizes = [20 * 1024 * 1024, 20 * 1024 * 1024, 20 * 1024 * 1024];
        assert_eq!(evicted_file_count(&sizes, budget), 1);
        assert_eq!(evicted_file_count(&sizes[..2], budget), 0);
    }

    #[test]
    fn input_file_serde_and_preview_masking_round_trip() {
        use nanocode_types::preview::{EventBody, EventOutput, event_value};
        use nanocode_types::tools::{ToolOutputBody, ToolOutputContent};

        let pdf_url = minimal_pdf_data_url("application/pdf");
        let item = ToolOutputContent::InputFile {
            file_data: pdf_url.clone(),
            filename: Some("report.pdf".to_owned()),
            detail: Some(nanocode_types::FileDetail::High),
        };
        let encoded = serde_json::to_value(&item).unwrap();
        assert_eq!(encoded["type"], "input_file");
        assert_eq!(encoded["filename"], "report.pdf");
        assert_eq!(encoded["detail"], "high");
        let decoded: ToolOutputContent = serde_json::from_value(encoded).unwrap();
        assert!(matches!(
            decoded,
            ToolOutputContent::InputFile {
                ref file_data,
                filename: Some(ref name),
                detail: Some(nanocode_types::FileDetail::High),
            } if file_data == &pdf_url && name == "report.pdf"
        ));

        let legacy: ToolOutputContent = serde_json::from_value(serde_json::json!({
            "type": "input_file",
            "file_data": pdf_url,
        }))
        .unwrap();
        assert!(matches!(
            legacy,
            ToolOutputContent::InputFile {
                filename: None,
                detail: None,
                ..
            }
        ));

        let body = ToolOutputBody::Content(vec![item]);
        let structured = serde_json::json!({
            "nested": { "file_data": pdf_url }
        });
        let event = EventOutput::for_tool("python", &body, &structured, None);
        let EventBody::Content(parts) = event.result else {
            panic!("expected content event body");
        };
        assert!(
            parts[0]["file_data"]
                .as_str()
                .unwrap()
                .contains("[omitted base64:")
        );
        assert!(parts[0]["encoded_bytes"].as_u64().unwrap() > 0);
        assert!(
            event.structured_result["nested"]["file_data"]
                .as_str()
                .unwrap()
                .contains("[omitted base64:")
        );
        assert!(
            event_value(&structured, false)["nested"]["file_data"]
                .as_str()
                .unwrap()
                .contains("[omitted base64:")
        );
    }

    #[test]
    fn classifies_invalid_file_api_error_for_repair_and_replaces_history() {
        let err = ResponsesError::api_event(
            r#"{"error":{"type":"invalid_request_error","code":"file_too_large","message":"file_too_large"}}"#
                .to_owned(),
        );
        assert!(matches!(err, ResponsesError::InvalidFileRequest { .. }));
        let repair = crate::client::__private::RejectedRequestRepair::for_error(&err);
        assert!(repair.replace_files);
        assert!(!repair.replace_audio);
        assert!(!repair.replace_images);

        let mut managed = ManagedSessionState::new(vec![ResponseItem::message(
            crate::client::responses::MessageRole::User,
            [ContentItem::input_file(
                minimal_pdf_data_url("application/pdf"),
                Some("big.pdf".into()),
                None,
            )],
        )]);
        assert!(managed.repair_rejected_request(repair));
        let repaired = managed.generation_request();
        assert_eq!(repaired.full().files_before(repaired.full().len()).0, 0);
    }

    #[test]
    fn user_input_file_prepares_canonical_content_item() {
        let alias = minimal_pdf_data_url("application/x-pdf");
        let rt = nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap();
        let prompt_input =
            nanocode_types::PromptInput::Content(vec![nanocode_types::UserInput::File {
                file_data: alias,
                filename: Some("../dir/doc.pdf".to_owned()),
            }]);
        let items = rt.block_on(nanocode_image::prepare_user_input(&prompt_input));
        assert_eq!(items.len(), 1);
        match &items[0] {
            ContentItem::InputFile {
                file_data,
                filename,
                detail,
            } => {
                assert!(file_data.starts_with("data:application/pdf;base64,"));
                assert_eq!(filename.as_deref(), Some("doc.pdf"));
                assert_eq!(detail, &None);
            }
            other => panic!("expected ContentItem::InputFile, got {other:?}"),
        }
    }

    #[test]
    fn view_pdf_native_handler_emits_forwardable_input_file_without_base64_in_metadata() {
        use nanocode_backend_codex_tools::{StandardTool, WorkspaceToolRuntime};
        use nanocode_tools::{ToolContext, ToolInput, ToolOutputBody, ToolOutputContent};

        let dir = std::env::temp_dir().join(format!(
            "nanocode-view-pdf-test-{}",
            nanocode_platform::uuid_v7()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let pdf_path = dir.join("spec.pdf");
        std::fs::write(&pdf_path, MINIMAL_PDF).unwrap();

        let runtime = WorkspaceToolRuntime::new(
            dir.clone(),
            &nanocode_home::SessionEnvironment::root("test"),
            Arc::new(nanocode_home::SessionContext::new(
                dir.clone(),
                nanocode_home::SessionSettings::default(),
                Vec::new(),
                nanocode_home::SessionShell::Disabled,
                None,
            )),
        );
        let rt = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ctx = ToolContext::new("gpt-6.3-astra", "sess-pdf", "call-pdf", &[], 10_000);
        let output = rt.block_on(
            runtime.execute_tool(
                StandardTool::ViewPdf.name(),
                ToolInput::Function(
                    serde_json::value::to_raw_value(&serde_json::json!({
                        "path": "spec.pdf",
                        "detail": "high"
                    }))
                    .unwrap(),
                ),
                ctx,
            ),
        );
        let _ = std::fs::remove_dir_all(&dir);

        assert!(output.success, "view_pdf failed: {:?}", output.output);
        let meta: serde_json::Value =
            serde_json::from_str(output.metadata.as_deref().unwrap().get()).unwrap();
        assert_eq!(meta["forward_file_attachments"], true);
        let structured = output.structured_result();
        assert_eq!(structured["filename"], "spec.pdf");
        assert_eq!(structured["media_type"], "application/pdf");
        assert_eq!(structured["detail"], "high");
        assert!(
            !structured.to_string().contains("base64"),
            "structured_result must not duplicate base64"
        );
        let event_text = output.event_text.as_deref().unwrap();
        assert!(event_text.contains("spec.pdf"));
        assert!(!event_text.contains("base64"));
        let ToolOutputBody::Content(items) = output.output else {
            panic!("expected content body");
        };
        assert!(matches!(
            &items[0],
            ToolOutputContent::InputFile {
                file_data,
                filename: Some(name),
                detail: Some(nanocode_types::FileDetail::High),
            } if file_data.starts_with("data:application/pdf;base64,") && name == "spec.pdf"
        ));
    }

    #[test]
    fn pdf_validator_checks_magic_alias_mime_and_filename_sanitization() {
        let loaded = nanocode_image::pdf::load_pdf_for_prompt(
            std::path::Path::new("/tmp/report.pdf"),
            MINIMAL_PDF,
        )
        .expect("minimal pdf loads");
        assert_eq!(loaded.filename, "report.pdf");
        assert_eq!(loaded.info.estimated_pages, Some(1));
        assert!(nanocode_image::pdf::validate_pdf_data_url(&loaded.file_data).is_ok());
        assert_eq!(
            nanocode_image::pdf::canonicalize_pdf_data_url(&loaded.file_data),
            None
        );

        let alias = minimal_pdf_data_url("application/x-pdf");
        assert!(nanocode_image::pdf::validate_pdf_data_url(&alias).is_ok());
        assert!(
            nanocode_image::pdf::canonicalize_pdf_data_url(&alias)
                .unwrap()
                .starts_with("data:application/pdf;base64,")
        );

        assert!(nanocode_image::pdf::validate_pdf_data_url("https://example.com/a.pdf").is_err());
        assert!(
            nanocode_image::pdf::validate_pdf_data_url("data:text/plain;base64,SGVsbG8=").is_err()
        );
        assert!(nanocode_image::pdf::validate_pdf_bytes(b"not a pdf").is_err());
        assert!(nanocode_image::pdf::validate_pdf_bytes(b"").is_err());
        assert_eq!(
            nanocode_image::pdf::sanitize_pdf_filename("../../evil\nname.pdf"),
            "evilname.pdf"
        );
        assert_eq!(
            nanocode_image::pdf::sanitize_pdf_filename("   "),
            "document.pdf"
        );
    }

    #[test]
    fn evicts_oldest_pdf_above_50_mib_and_resumes_continuation_next_turn() {
        // Two 26 MiB valid PDFs exceed the 50 MiB combined budget; oldest is evicted,
        // and a subsequent text-only turn resumes previous_response_id continuation.
        let mut raw = Vec::with_capacity(26 * 1024 * 1024);
        raw.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Type /Page >>\nendobj\n");
        raw.resize(26 * 1024 * 1024 - 7, b' ');
        raw.extend_from_slice(b"\n%%EOF\n");
        let mut b64 = String::new();
        STANDARD.encode_string(&raw, &mut b64);
        let big_url = format!("data:application/pdf;base64,{b64}");

        let mut managed = ManagedSessionState::new(vec![ResponseItem::message(
            crate::client::responses::MessageRole::User,
            [ContentItem::input_file(
                big_url.clone(),
                Some("p1.pdf".into()),
                None,
            )],
        )]);
        let astra = ModelConfig::for_sim(Model::Astra63);
        let first_req = managed.generation_request();
        let first_sent = evict_files(&first_req, &astra);
        assert_eq!(first_sent.full().files_before(first_sent.full().len()).0, 1);

        managed
            .complete_generation(
                first_req,
                Some("resp_pdf_1".to_owned()),
                vec![ResponseItem::message(
                    crate::client::responses::MessageRole::Assistant,
                    [ContentItem::output_text("read p1")],
                )],
                None,
                true,
            )
            .unwrap();
        managed.commit().unwrap();
        managed.append([ResponseItem::message(
            crate::client::responses::MessageRole::User,
            [ContentItem::input_file(
                big_url,
                Some("p2.pdf".into()),
                None,
            )],
        )]);
        let second_req = managed.generation_request();
        assert_eq!(second_req.previous_response_id(), Some("resp_pdf_1"));
        let second_sent = evict_files(&second_req, &astra);
        assert_eq!(
            second_sent.full().files_before(second_sent.full().len()).0,
            1
        );
        assert_eq!(
            second_sent.previous_response_id(),
            None,
            "eviction of earlier PDF must invalidate continuation once"
        );

        managed
            .complete_generation(
                second_req,
                Some("resp_pdf_2".to_owned()),
                vec![ResponseItem::message(
                    crate::client::responses::MessageRole::Assistant,
                    [ContentItem::output_text("read p2")],
                )],
                None,
                true,
            )
            .unwrap();
        managed.commit().unwrap();
        managed.append([ResponseItem::message(
            crate::client::responses::MessageRole::User,
            [ContentItem::input_text("follow-up")],
        )]);
        let third_req = managed.generation_request();
        let third_sent = evict_files(&third_req, &astra);
        assert_eq!(
            third_sent.previous_response_id(),
            Some("resp_pdf_2"),
            "subsequent turn with unchanged eviction set must resume continuation"
        );
    }

    #[test]
    fn missing_or_dirty_filename_defaults_at_prepare_and_wire_boundaries() {
        let pdf_url = minimal_pdf_data_url("application/pdf");

        let prepared = nanocode_image::prepare_embedded_user_input(
            &nanocode_types::PromptInput::Content(vec![nanocode_types::UserInput::File {
                file_data: pdf_url.clone(),
                filename: None,
            }]),
        );
        match &prepared[0] {
            ContentItem::InputFile { filename, .. } => {
                assert_eq!(
                    filename.as_deref(),
                    Some(nanocode_image::pdf::DEFAULT_PDF_FILENAME)
                );
            }
            other => panic!("expected InputFile, got {other:?}"),
        }

        let managed = ManagedSessionState::new(vec![ResponseItem::message(
            crate::client::responses::MessageRole::User,
            [
                ContentItem::input_file(pdf_url.clone(), None, None),
                ContentItem::input_file(pdf_url, Some("../../bad\nname.pdf".into()), None),
            ],
        )]);
        let astra = ModelConfig::for_sim(Model::Astra63);
        let sent = evict_files(&managed.generation_request(), &astra);
        let items: Vec<_> = sent.full().iter_from(0).collect();
        match items[0] {
            ResponseItem::Message { content, .. } => {
                match &content[0] {
                    ContentItem::InputFile { filename, .. } => {
                        assert_eq!(filename.as_deref(), Some("document.pdf"));
                    }
                    other => panic!("expected InputFile, got {other:?}"),
                }
                match &content[1] {
                    ContentItem::InputFile { filename, .. } => {
                        assert_eq!(filename.as_deref(), Some("badname.pdf"));
                    }
                    other => panic!("expected InputFile, got {other:?}"),
                }
            }
            other => panic!("expected user message, got {other:?}"),
        }
    }

    #[test]
    fn remote_compaction_budget_drops_oversized_pdf_from_retained_messages() {
        let mut big_pdf = Vec::from(b"%PDF-1.4\n".as_slice());
        for i in 1..=100 {
            big_pdf.extend_from_slice(format!("{i} 0 obj\n<< /Type /Page >>\nendobj\n").as_bytes());
        }
        big_pdf.extend_from_slice(b"%%EOF\n");
        let mut encoded = String::new();
        STANDARD.encode_string(&big_pdf, &mut encoded);
        let big_url = format!("data:application/pdf;base64,{encoded}");

        let history = vec![ResponseItem::message(
            crate::client::responses::MessageRole::User,
            [
                ContentItem::input_text("summarize this deck"),
                ContentItem::input_file(big_url, Some("deck.pdf".into()), None),
            ],
        )];
        let compaction_item: ResponseItem = serde_json::from_value(serde_json::json!({
            "type": "compaction",
            "encrypted_content": "enc"
        }))
        .unwrap();
        let retained =
            crate::client::__private::compaction::install_history(&history, &[], compaction_item);
        let has_pdf = retained.iter().any(|item| match item {
            ResponseItem::Message { content, .. } => content
                .iter()
                .any(|part| matches!(part, ContentItem::InputFile { .. })),
            _ => false,
        });
        assert!(
            !has_pdf,
            "100-page PDF (~150k tokens) must not survive 64k retained budget"
        );
        let kept_text = retained.iter().any(|item| match item {
            ResponseItem::Message { content, .. } => content.iter().any(|part| match part {
                ContentItem::InputText { text } => text.contains("summarize this deck"),
                _ => false,
            }),
            _ => false,
        });
        assert!(
            kept_text,
            "accompanying text within budget should be preserved"
        );
    }
}
