use std::{collections::HashSet, fmt};

use serde::{
    Deserialize, Deserializer,
    de::{Error as _, MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;

use crate::{RequestId, jsonrpc::JSONRPC_VERSION};

pub(super) fn direct_result(wire: &[u8], id: &RequestId, result: &Value) -> bool {
    let Value::Object(fields) = result else {
        return false;
    };
    if !wire.trim_ascii_start().starts_with(b"{")
        || !fields.get("content").is_some_and(Value::is_array)
        || !fields.iter().all(|(name, value)| match name.as_str() {
            "content" => true,
            "structuredContent" | "_meta" => value.is_object(),
            "isError" => value == false,
            _ => false,
        })
    {
        return false;
    }
    serde_json::from_slice::<Success>(wire)
        .is_ok_and(|reply| reply.jsonrpc == JSONRPC_VERSION && *id == RequestId::Number(reply.id))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Success {
    jsonrpc: String,
    id: i64,
    #[serde(rename = "result")]
    _result: Unique,
}

struct Unique;

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> Visitor<'de> for Unique {
    type Value = Self;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON with unique keys")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self, A::Error> {
        let mut keys = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if matches!(
                key.as_str(),
                "$serde_json::private::RawValue" | "$serde_json::private::Number"
            ) || !keys.insert(key)
            {
                return Err(A::Error::custom("ambiguous JSON key"));
            }
            map.next_value::<Self>()?;
        }
        Ok(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self, A::Error> {
        while seq.next_element::<Self>()?.is_some() {}
        Ok(self)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_str<E>(self, _: &str) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Self, E> {
        Ok(self)
    }
    fn visit_unit<E>(self) -> Result<Self, E> {
        Ok(self)
    }
}
