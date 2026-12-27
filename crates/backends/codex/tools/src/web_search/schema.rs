use nanocode_tools::SchemaSettings;
use serde_json::{Map, Value};

use super::SearchCommands;

pub fn commands_schema() -> nanocode_types::responses::JsonSchema {
    nanocode_tools::lazy_json_schema!(generate_commands_schema())
}

fn generate_commands_schema() -> Value {
    let mut schema = SchemaSettings {
        inline_subschemas: true,
        option_add_null_type: false,
        ..SchemaSettings::draft2019_09()
    }
    .root_schema_for::<SearchCommands>();
    let mut tool_schema = Map::new();
    for key in [
        "properties",
        "required",
        "type",
        "additionalProperties",
        "$defs",
        "definitions",
    ] {
        if let Some(value) = schema.remove(key) {
            tool_schema.insert(key.to_owned(), value);
        }
    }
    let mut schema = Value::Object(tool_schema);
    let open = &mut schema["properties"]["open"];
    open["minItems"] = Value::from(1);
    open["description"] = Value::from("Omit unused command arrays instead of sending [].");
    schema
}
