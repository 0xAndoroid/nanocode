use serde_json::Value;

use crate::code_mode_description::image_reader;

const READER_FIELD: &str = "image_reader";

fn reader(tool: &Value) -> Option<(&str, &'static str)> {
    let name = tool
        .get("tool_name")
        .or_else(|| tool.get("name"))
        .and_then(Value::as_str)?;
    let field = image_reader(name)?;
    if let Some(properties) = tool
        .get("input_schema")
        .and_then(|schema| schema.get("properties"))
        .and_then(Value::as_object)
        && !properties.contains_key(field)
    {
        return None;
    }
    Some((name, field))
}

pub(super) fn with_reader(tools: impl IntoIterator<Item = Value>) -> impl Iterator<Item = Value> {
    let mut found = false;
    tools.into_iter().map(move |mut tool| {
        if !found && let Some((_, field)) = reader(&tool) {
            tool[READER_FIELD] = Value::from(field);
            found = true;
        }
        tool
    })
}
