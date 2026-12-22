use std::{collections::HashMap, hash::Hash};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ElisionMessageKind {
    TurnStart,
    MidTurnUser,
    ToolResults,
    FinalReply,
    ToolUseReply,
    System,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ToolImageSource<'a> {
    Path(&'a str),
    Tool(&'a str),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ElisionMessage<Id> {
    pub id: Id,
    pub kind: ElisionMessageKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ToolImage<'a, Id> {
    pub message_id: Id,
    pub source: ToolImageSource<'a>,
    pub tool_use_id: &'a str,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ElidedImage<Id> {
    pub message_id: Id,
    pub image_index: usize,
    pub placeholder: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ElisionPlan<Id> {
    pub finished_end: usize,
    pub floor: Option<Id>,
    pub elided: Vec<ElidedImage<Id>>,
}

#[must_use]
pub fn finished_turns_end(kinds: &[ElisionMessageKind]) -> usize {
    let mut index = kinds.len();
    while index > 0 {
        index -= 1;
        if kinds[index] != ElisionMessageKind::FinalReply {
            continue;
        }
        let next = kinds[index + 1..].iter().find(|kind| {
            !matches!(
                kind,
                ElisionMessageKind::System | ElisionMessageKind::MidTurnUser
            )
        });
        if matches!(next, Some(ElisionMessageKind::TurnStart)) {
            let end = index + 1;
            assert!(end < kinds.len());
            assert_eq!(kinds[end - 1], ElisionMessageKind::FinalReply);
            return end;
        }
    }
    0
}

#[must_use]
pub fn elision_placeholder(source: &ToolImageSource<'_>, tool_use_id: &str) -> String {
    let history = "if you saw it then, its absence here is no reason to doubt what you said then";
    let text = match source {
        ToolImageSource::Path(path) => format!(
            "[image no longer attached now that its turn has ended: {path} \
             (tool call {tool_use_id}); {history}; read the file again before saying \
             anything new about it]"
        ),
        ToolImageSource::Tool(name) => format!(
            "[image from {name} no longer attached now that its turn has ended \
             (tool call {tool_use_id}); {history}; to look again, read the file it \
             came from or recapture it]"
        ),
    };
    assert!(text.starts_with('['));
    assert!(text.ends_with(']'));
    text
}

#[must_use]
pub fn plan_elision<Id: Copy + Eq + Hash>(
    messages: &[ElisionMessage<Id>],
    images: &[ToolImage<'_, Id>],
) -> ElisionPlan<Id> {
    let kinds: Vec<ElisionMessageKind> = messages.iter().map(|message| message.kind).collect();
    let finished_end = finished_turns_end(&kinds);
    assert!(finished_end <= messages.len());
    if images.is_empty() {
        assert!(finished_end == 0 || kinds[finished_end - 1] == ElisionMessageKind::FinalReply);
        return ElisionPlan {
            finished_end,
            floor: None,
            elided: Vec::new(),
        };
    }

    let mut positions = HashMap::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        positions.entry(message.id).or_insert(index);
    }

    let previous_end = if finished_end > 0 {
        assert_eq!(kinds[finished_end - 1], ElisionMessageKind::FinalReply);
        finished_turns_end(&kinds[..finished_end - 1])
    } else {
        0
    };
    assert!(previous_end <= finished_end);

    let mut open_first: Option<usize> = None;
    let mut finished_first: Option<usize> = None;
    let mut elided = Vec::new();
    for (image_index, image) in images.iter().enumerate() {
        let Some(&stored_index) = positions.get(&image.message_id) else {
            continue;
        };
        if stored_index >= finished_end {
            open_first = Some(open_first.map_or(stored_index, |best| best.min(stored_index)));
        } else {
            if stored_index >= previous_end {
                finished_first =
                    Some(finished_first.map_or(stored_index, |best| best.min(stored_index)));
            }
            elided.push(ElidedImage {
                message_id: image.message_id,
                image_index,
                placeholder: elision_placeholder(&image.source, image.tool_use_id),
            });
        }
    }

    let floor = open_first
        .or(finished_first)
        .map(|index| messages[index].id);
    ElisionPlan {
        finished_end,
        floor,
        elided,
    }
}
