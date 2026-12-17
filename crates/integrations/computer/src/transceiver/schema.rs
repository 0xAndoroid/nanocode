use super::{MAX_INK_POINTS, MAX_UPDATES_PER_BATCH};
use serde_json::{Map, Value, json};

fn object(properties: Map<String, Value>) -> Value {
    let required: Vec<_> = properties.keys().collect();
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false
    })
}

fn command(kind: &str, fields: &[(&str, &Value)]) -> Value {
    let mut properties = Map::new();
    properties.insert("type".into(), json!({"type":"string", "enum":[kind]}));
    for &(key, schema) in fields {
        properties.insert(key.to_owned(), schema.clone());
    }
    object(properties)
}

fn axis(integer: &Value) -> Value {
    let absolute = json!({"type":"integer","minimum":0,"maximum":i32::MAX});
    json!({"anyOf":[
        absolute,
        object(Map::from_iter([("absolute".into(), absolute.clone())])),
        object(Map::from_iter([("relative".into(), integer.clone())]))
    ]})
}

fn ink() -> Value {
    let tool = json!({"type":"string","enum":[
        "pen","pen2","pen3","pen4","pen5","pen6","pen7","text1"
    ]});
    let points = json!({
        "type":"array", "minItems":1, "maxItems":MAX_INK_POINTS,
        "items":{"type":"string","pattern":"^[0-9]{1,5},[0-9]{1,5}$"}
    });
    let string = json!({"type":["string","null"]});
    let gesture = json!({"type":["string","null"],"enum":["stroke",null]});
    let size = json!({"type":["number","null"],"exclusiveMinimum":0});
    command(
        "computer.ink",
        &[
            ("tool", &tool),
            ("points", &points),
            ("text", &string),
            ("color", &string),
            ("gesture", &gesture),
            ("size", &size),
        ],
    )
}

#[must_use]
pub fn skydive_command_batch_json_schema() -> Value {
    let integer = json!({"type":"integer","minimum":i32::MIN,"maximum":i32::MAX});
    let axis = axis(&integer);
    let coordinate = json!({"type":["number","null"],"minimum":0});
    let button = json!({"type":"string","enum":["left","right","middle"]});
    let release = json!({"type":["string","null"],"enum":["left","right","middle",null]});
    let click = [("button", &button), ("x", &coordinate), ("y", &coordinate)];
    let string = json!({"type":"string"});
    let optional = json!({"type":["string","null"]});
    let modifier = json!({"type":"string","enum":["shift","ctrl","cmd","option"]});
    let duration = json!({"type":"integer","minimum":0,"maximum":u64::MAX});
    let commands = [
        command("computer.move", &[("x", &axis), ("y", &axis)]),
        command("computer.click", &click),
        command("computer.double_click", &click),
        command("computer.drag", &[("button", &button)]),
        command(
            "computer.release",
            &[("key", &optional), ("button", &release)],
        ),
        command("computer.scroll", &[("dx", &integer), ("dy", &integer)]),
        command("computer.hold", &[("key", &modifier)]),
        command(
            "computer.press",
            &[("key", &optional), ("character", &optional)],
        ),
        command("computer.hotkey", &[("name", &string)]),
        command("computer.text", &[("text", &string)]),
        command("computer.sleep", &[("ms", &duration)]),
        ink(),
        command("computer.annotations.clear", &[]),
        command("computer.label", &[("text", &string)]),
        command("computer.stop", &[]),
        command("computer.hangup", &[]),
    ];
    let items = json!({
        "type":"array","maxItems":MAX_UPDATES_PER_BATCH,"items":{"anyOf":commands}
    });
    object(Map::from_iter([("commands".into(), items)]))
}
