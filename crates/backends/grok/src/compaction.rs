use crate::prompts::wrap_user_query;
use nanocode_backend_grok_client::{ContentPart, GrokItem, GrokToolSpec, estimate_items_tokens};
use nanocode_backend_grok_tools::TodoItem;
use serde::{Deserialize, Serialize};

pub const MIN_SUMMARY_SEED_CHARS: usize = 500;
pub const MIN_DEGENERATE_CHECK_INPUT_TOKENS: u64 = 2_000;
pub const DEFAULT_COMPACTION_INPUT_RESERVE_TOKENS: u64 = 32_768;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionStrategy {
    #[default]
    Summary,
    Server,
}

#[must_use]
pub fn estimate_tool_specs_tokens(specs: &[GrokToolSpec]) -> u64 {
    let bytes = serde_json::to_vec(specs).map_or(0, |encoded| encoded.len());
    u64::try_from(bytes.div_ceil(4)).unwrap_or(u64::MAX)
}

const FULL_REPLACE_SUMMARY_TEMPLATE: &str = concat!(
    "Your task is to produce a faithful, concise summary of the conversation so far so that a successor assistant can continue the work seamlessly after the earlier turns are discarded. ",
    "The successor will see the user's original query plus this summary. Capture what is needed to continue — the user's explicit requests, your most recent actions, key technical details, ",
    "file paths, commands, configuration, and architectural decisions — but be economical: prefer tight prose and short references over long verbatim dumps, and do not pad. ",
    "A focused summary that fits is far more useful than an exhaustive one that gets cut off, so aim for at most a few thousand words.\n",
    "{user_context_section}",
    "CRITICAL: If earlier turns include a prior compaction summary (marked with <conversation_summary> tags or a \"This session is being continued\" preamble), ",
    "treat it as authoritative for the early history and carry its still-relevant information forward into your new summary so nothing important is lost across successive compactions.\n\n",
    "Think through the conversation in your private reasoning before writing; do NOT emit a separate analysis block. ",
    "Output the final summary inside a single <summary>...</summary> block, organized into the following numbered sections. ",
    "Include every section heading even if a section is empty (write \"None\" in that case):\n\n",
    "1. Primary Request and Intent: All of the user's explicit requests and their underlying intent, in detail. Preserve nuance and any constraints, scope boundaries, or stated preferences.\n",
    "2. Key Technical Concepts: All important technologies, languages, frameworks, libraries, tools, and patterns discussed or relied upon.\n",
    "3. Files and Code Sections: Every file examined, created, or modified. For each, give the full path, why it matters, and the relevant code — include full snippets of any code you wrote or changed (with the most recent edits in full), not just descriptions.\n",
    "4. Errors and Fixes: Every error, failed command, or test/build failure encountered, the root cause, and exactly how it was fixed. Note any fix that came from user feedback verbatim.\n",
    "5. Problem Solving: Problems already solved and any in-progress diagnosis or troubleshooting, including hypotheses still being evaluated.\n",
    "6. All User Messages: List ALL messages from the user that are not tool results, in order. These are critical for understanding intent and how it evolved. IMPORTANT: Do NOT include this summarization instruction itself — it is a system-generated compaction prompt, not a real user message.\n",
    "7. Pending Tasks: Tasks the user has explicitly asked for that are not yet complete. Do not invent tasks the user never requested.\n",
    "8. Current Work: Precisely what you were doing immediately before this summary request, with the most recent file names, code, commands, and state. Be specific enough that work can resume mid-stream.\n",
    "9. Optional Next Step: The single next step that directly continues the most recent work, strictly in line with the user's latest explicit request. If the prior task was finished, only propose a next step if it is clearly part of the user's stated goal — otherwise state that you should confirm with the user before proceeding. When a next step exists, include a direct verbatim quote from the most recent messages showing exactly what you were doing and where you left off, so the task is interpreted without drift.\n\n",
    "IMPORTANT: Do NOT call or use any tools. Respond with ONLY the <summary>...</summary> block as your text output, and nothing after the closing </summary> tag."
);

#[must_use]
pub fn build_summary_prompt(user_context: Option<&str>) -> String {
    let section = match user_context.map(str::trim).filter(|text| !text.is_empty()) {
        Some(context) => format!(
            "\n\n**User-provided context for this compaction:**\n{context}\n\nPlease incorporate this context into your summary, ensuring it is prominently addressed in the relevant sections.\n\n"
        ),
        None => String::new(),
    };
    FULL_REPLACE_SUMMARY_TEMPLATE.replace("{user_context_section}", &section)
}

#[must_use]
pub fn format_compact_summary(summary: &str) -> String {
    let mut result = summary.to_owned();
    while let Some(start) = result.find("<analysis>") {
        let is_leading = match result.find("<summary>") {
            Some(sp) => start < sp || result[sp + "<summary>".len()..start].trim().is_empty(),
            None => result[..start].trim().is_empty(),
        };
        if !is_leading {
            break;
        }
        match result[start..].find("</analysis>") {
            Some(rel) => {
                let end = start + rel + "</analysis>".len();
                result = format!("{}{}", &result[..start], &result[end..]);
            }
            None => {
                let drop_to = result[start..]
                    .find("<summary>")
                    .map_or(result.len(), |rel| start + rel);
                result = format!("{}{}", &result[..start], &result[drop_to..]);
                break;
            }
        }
    }

    if let Some(start) = result.find("<summary>")
        && let Some(end) = result.rfind("</summary>")
        && end > start
    {
        let before = result[..start].to_owned();
        let after = result[end + "</summary>".len()..].to_owned();
        let inner = strip_leading_scratchpad(result[start + "<summary>".len()..end].trim());
        result = format!("{before}Summary:\n{inner}{after}");
    }

    result = neutralize_compaction_control_tokens(&result);
    while result.contains("\n\n\n") {
        result = result.replace("\n\n\n", "\n\n");
    }
    result.trim().to_owned()
}

fn strip_leading_scratchpad(inner: &str) -> String {
    let mut slice = inner.trim();
    let lead = slice.trim_start_matches(['#', '*', '-', '>', ' ', '\t']);
    if !lead.starts_with(|character: char| character.is_ascii_digit())
        && let Some(pos) = slice.rfind("</analysis>")
    {
        slice = slice[pos + "</analysis>".len()..].trim_start();
    }
    if let Some(rest) = slice.strip_prefix("<summary>") {
        slice = rest.trim_start();
    }
    slice.to_owned()
}

fn neutralize_compaction_control_tokens(text: &str) -> String {
    text.replace("</summary>", "<\u{200b}/summary>")
        .replace("<summary>", "<\u{200b}summary>")
        .replace("</analysis>", "<\u{200b}/analysis>")
        .replace("<analysis>", "<\u{200b}analysis>")
        .replace("</summary_request>", "<\u{200b}/summary_request>")
        .replace("<summary_request>", "<\u{200b}summary_request>")
}

#[must_use]
pub fn is_degenerate_summary(raw_summary: &str, input_tokens: u64) -> bool {
    if input_tokens < MIN_DEGENERATE_CHECK_INPUT_TOKENS {
        return format_compact_summary(raw_summary).trim().is_empty();
    }
    format_compact_summary(raw_summary).chars().count() < MIN_SUMMARY_SEED_CHARS
}

#[must_use]
pub fn format_compact_summary_content(raw_summary: &str) -> String {
    let cleaned = format_compact_summary(raw_summary);
    format!(
        "This session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.\n\n{cleaned}"
    )
}

#[must_use]
pub fn prepare_verbatim_for_summarization(items: &[GrokItem]) -> Vec<GrokItem> {
    let mut out = items.to_vec();
    while matches!(out.last(), Some(GrokItem::Assistant { tool_calls, .. }) if !tool_calls.is_empty())
    {
        out.pop();
    }
    out
}

#[must_use]
pub fn prepare_lossy_for_summarization(items: &[GrokItem], max_tokens: u64) -> Vec<GrokItem> {
    let stripped: Vec<GrokItem> = items
        .iter()
        .filter_map(|item| match item {
            GrokItem::ToolResult { .. }
            | GrokItem::BackendToolCall { .. }
            | GrokItem::Reasoning { .. } => None,
            GrokItem::Assistant {
                content,
                tool_calls,
                model,
            } => {
                let mut text = content.clone();
                if !tool_calls.is_empty() {
                    let names: Vec<&str> =
                        tool_calls.iter().map(|call| call.name.as_str()).collect();
                    let note = format!("\n[Called tools: {}]", names.join(", "));
                    text.push_str(&note);
                }
                Some(GrokItem::Assistant {
                    content: text,
                    tool_calls: Vec::new(),
                    model: model.clone(),
                })
            }
            GrokItem::User { content, synthetic } => {
                let parts = content
                    .iter()
                    .map(|part| match part {
                        ContentPart::Text { text } => ContentPart::Text { text: text.clone() },
                        ContentPart::Image { .. } => ContentPart::Text {
                            text: "[image]".to_owned(),
                        },
                        ContentPart::File { filename, .. } => ContentPart::Text {
                            text: filename.as_deref().map_or_else(
                                || "[file]".to_owned(),
                                |name| format!("[file: {name}]"),
                            ),
                        },
                    })
                    .collect();
                Some(GrokItem::User {
                    content: parts,
                    synthetic: *synthetic,
                })
            }
            other => Some(other.clone()),
        })
        .collect();
    fit_conversation_to_budget(stripped, max_tokens)
}

#[must_use]
pub fn fit_conversation_to_budget(items: Vec<GrokItem>, max_tokens: u64) -> Vec<GrokItem> {
    if estimate_items_tokens(&items) <= max_tokens {
        return items;
    }
    let mut head = Vec::new();
    let mut body = items;
    if matches!(body.first(), Some(GrokItem::System { .. })) {
        head.push(body.remove(0));
    }
    let mut groups: Vec<Vec<GrokItem>> = Vec::new();
    let mut current: Vec<GrokItem> = Vec::new();
    for item in body {
        let starts_new_group = matches!(
            item,
            GrokItem::User { .. } | GrokItem::System { .. } | GrokItem::Compaction { .. }
        );
        if starts_new_group && !current.is_empty() {
            groups.push(std::mem::take(&mut current));
        }
        current.push(item);
    }
    if !current.is_empty() {
        groups.push(current);
    }

    let head_tokens = estimate_items_tokens(&head);
    let remaining_budget = max_tokens.saturating_sub(head_tokens);
    let mut kept_rev: Vec<Vec<GrokItem>> = Vec::new();
    let mut used = 0_u64;
    for mut group in groups.into_iter().rev() {
        let cost = estimate_items_tokens(&group);
        if !kept_rev.is_empty() && used.saturating_add(cost) > remaining_budget {
            break;
        }
        if kept_rev.is_empty() && cost > remaining_budget {
            truncate_group_tool_results(&mut group, remaining_budget);
        }
        used = used.saturating_add(estimate_items_tokens(&group));
        kept_rev.push(group);
    }
    kept_rev.reverse();
    for group in kept_rev {
        head.extend(group);
    }
    head
}

fn truncate_group_tool_results(group: &mut [GrokItem], budget_tokens: u64) {
    if estimate_items_tokens(group) <= budget_tokens {
        return;
    }
    let budget_bytes = usize::try_from(budget_tokens.saturating_mul(4)).unwrap_or(usize::MAX);
    let mut fixed_bytes = 0_usize;
    let mut tool_result_count = 0_usize;
    for item in group.iter() {
        match item {
            GrokItem::ToolResult {
                content, images, ..
            } => {
                let image_bytes: usize = images.iter().map(ContentPart::estimated_bytes).sum();
                fixed_bytes = fixed_bytes.saturating_add(image_bytes);
                if !content.is_empty() {
                    tool_result_count += 1;
                }
            }
            other => {
                fixed_bytes = fixed_bytes.saturating_add(other.estimated_bytes());
            }
        }
    }
    if tool_result_count == 0 {
        return;
    }
    let available_tool_bytes = budget_bytes.saturating_sub(fixed_bytes);
    let per_result_max = available_tool_bytes / tool_result_count;
    for item in group.iter_mut() {
        if let GrokItem::ToolResult { content, .. } = item
            && content.len() > per_result_max
        {
            *content = middle_truncate(content, per_result_max);
        }
    }
}

fn middle_truncate(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    const MARKER: &str = "\n...[truncated]...\n";
    if max_bytes <= MARKER.len() + 2 {
        let mut end = max_bytes.min(text.len());
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        return text[..end].to_owned();
    }
    let keep = max_bytes - MARKER.len();
    let head_budget = keep / 2;
    let tail_budget = keep - head_budget;
    let mut head_end = head_budget.min(text.len());
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(tail_budget);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    format!("{}{MARKER}{}", &text[..head_end], &text[tail_start..])
}

#[must_use]
pub fn extract_recent_messages(items: &[GrokItem], max_tokens: u64) -> Vec<GrokItem> {
    if max_tokens == 0 {
        return Vec::new();
    }
    let Some(last_user_idx) = items.iter().rposition(is_real_nonempty_user_query) else {
        return Vec::new();
    };
    let mut tail = items[last_user_idx + 1..].to_vec();
    while let Some(last_assistant_idx) = tail.iter().rposition(
        |item| matches!(item, GrokItem::Assistant { tool_calls, .. } if !tool_calls.is_empty()),
    ) {
        let missing_result = match &tail[last_assistant_idx] {
            GrokItem::Assistant { tool_calls, .. } => tool_calls.iter().any(|call| {
                !tail[last_assistant_idx + 1..].iter().any(|item| {
                    matches!(item, GrokItem::ToolResult { call_id, .. } if call_id == &call.id)
                })
            }),
            _ => false,
        };
        if missing_result {
            tail.truncate(last_assistant_idx);
        } else {
            break;
        }
    }
    if tail.is_empty() || estimate_items_tokens(&tail) > max_tokens {
        return Vec::new();
    }
    tail
}

fn is_real_nonempty_user_query(item: &GrokItem) -> bool {
    match item {
        GrokItem::User {
            content,
            synthetic: false,
        } => {
            let raw = content
                .iter()
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            !unwrap_user_query(&raw).trim().is_empty()
        }
        _ => false,
    }
}

#[must_use]
pub fn build_state_reminder(edited_paths: &[String], todos: &[TodoItem]) -> Option<String> {
    let mut sections = Vec::new();
    if !edited_paths.is_empty() {
        let list = edited_paths
            .iter()
            .map(|path| format!("- {path}"))
            .collect::<Vec<_>>()
            .join("\n");
        sections.push(format!("Files modified in this session:\n{list}"));
    }
    if !todos.is_empty() {
        let list = todos
            .iter()
            .map(|item| format!("- [{}] {}: {}", item.status.as_str(), item.id, item.content))
            .collect::<Vec<_>>()
            .join("\n");
        sections.push(format!("Current todo list:\n{list}"));
    }
    if sections.is_empty() {
        None
    } else {
        Some(format!(
            "<system-reminder>\n{}\n</system-reminder>",
            sections.join("\n\n")
        ))
    }
}

#[must_use]
pub fn last_real_user_query(items: &[GrokItem]) -> Option<String> {
    items.iter().rev().find_map(|item| match item {
        GrokItem::User {
            content,
            synthetic: false,
        } => {
            let raw = content
                .iter()
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            let unwrapped = unwrap_user_query(&raw);
            (!unwrapped.trim().is_empty()).then_some(unwrapped)
        }
        _ => None,
    })
}

fn unwrap_user_query(text: &str) -> String {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("<user_query>")
        && let Some(inner) = rest.strip_suffix("</user_query>")
    {
        return inner.trim().to_owned();
    }
    trimmed.to_owned()
}

#[must_use]
pub fn build_compacted_history(
    system_prompt: String,
    user_info: String,
    agents_md_reminder: Option<String>,
    last_user_query: Option<String>,
    raw_summary: &str,
    state_reminder: Option<String>,
    auto_continue: Option<&str>,
) -> Vec<GrokItem> {
    build_compacted_history_with_recent(
        system_prompt,
        user_info,
        agents_md_reminder,
        last_user_query,
        Vec::new(),
        raw_summary,
        state_reminder,
        auto_continue,
    )
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_compacted_history_with_recent(
    system_prompt: String,
    user_info: String,
    agents_md_reminder: Option<String>,
    last_user_query: Option<String>,
    recent_messages: Vec<GrokItem>,
    raw_summary: &str,
    state_reminder: Option<String>,
    auto_continue: Option<&str>,
) -> Vec<GrokItem> {
    let mut compacted = vec![
        GrokItem::system(system_prompt),
        GrokItem::user_meta(user_info),
    ];
    if let Some(agents) = agents_md_reminder {
        compacted.push(GrokItem::user_meta(agents));
    }
    if let Some(query) = last_user_query {
        compacted.push(GrokItem::user_text(wrap_user_query(&query)));
    }
    compacted.extend(recent_messages);
    compacted.push(GrokItem::user_meta(format_compact_summary_content(
        raw_summary,
    )));
    if let Some(reminder) = state_reminder {
        compacted.push(GrokItem::user_meta(reminder));
    }
    if let Some(prompt) = auto_continue {
        compacted.push(GrokItem::user_meta(prompt));
    }
    compacted
}
