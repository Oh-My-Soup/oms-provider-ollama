//! JSON Schema sanitizer for Ollama's Go `/api/chat` tool-definition unmarshaller.
//!
//! Faithful to upstream `sanitizeSchemaForOllama` in
//! `oh-my-soup/packages/ai/src/utils/schema/normalize.ts` plus stripping JSON Schema
//! draft-2020 meta-keywords (`$schema`, `$id`, `$comment`, `$vocabulary`, `$anchor`,
//! `$dynamicRef`, `$dynamicAnchor`) so modern schemas never trigger Ollama HTTP 400 errors.

use serde_json::{Map, Value, json};

const UNSUPPORTED_META_KEYS: &[&str] = &[
    "$schema",
    "$id",
    "$comment",
    "$vocabulary",
    "$anchor",
    "$dynamicRef",
    "$dynamicAnchor",
];

const SUBSCHEMA_MAP_KEYS: &[&str] = &[
    "properties",
    "patternProperties",
    "dependencies",
    "dependentSchemas",
    "$defs",
    "definitions",
];

const SUBSCHEMA_ARRAY_KEYS: &[&str] = &["anyOf", "oneOf", "allOf", "prefixItems"];

const OLLAMA_SCHEMA_VALUE_KEYS: &[&str] = &[
    "items",
    "additionalItems",
    "contains",
    "contentSchema",
    "propertyNames",
    "if",
    "then",
    "else",
    "not",
    "additionalProperties",
    "unevaluatedItems",
    "unevaluatedProperties",
];

fn open_subschema_widening() -> Value {
    json!({
        "anyOf": [
            { "type": "string" },
            { "type": "number" },
            { "type": "boolean" },
            { "type": "object" },
            { "type": "array" },
            { "type": "null" }
        ]
    })
}

/// Sanitize a JSON Schema value for Ollama `/api/chat` tool calling:
/// - Strips unsupported draft-2020 meta-keywords (`$schema`, `$id`, `$comment`, etc.).
/// - Strips boolean `additionalProperties` / `unevaluatedProperties` (while recursively
///   sanitizing object-valued schemas in those slots).
/// - Widens bare boolean subschemas (`true` -> explicit primitive union, `false` -> `{"not": ...}`).
/// - Normalizes array `"type"` (`["string", "null"]` -> `"string"`, multi-type unions -> `allOf: [{ anyOf: [...] }]`).
/// - Recursively sanitizes subschema maps, subschema arrays, and subschema-valued keywords.
pub fn sanitize_schema_for_ollama(schema: &Value) -> Value {
    normalize_node(schema)
}

fn normalize_node(value: &Value) -> Value {
    match value {
        Value::Bool(true) => open_subschema_widening(),
        Value::Bool(false) => json!({ "not": open_subschema_widening() }),
        Value::Array(items) => Value::Array(items.iter().map(normalize_node).collect()),
        Value::Object(map) => normalize_object(map),
        other => other.clone(),
    }
}

fn normalize_object(map: &Map<String, Value>) -> Value {
    let mut out = Map::with_capacity(map.len());
    let mut type_alternatives: Option<Vec<Value>> = None;

    for (key, child) in map {
        if UNSUPPORTED_META_KEYS.contains(&key.as_str()) {
            continue;
        }
        if (key == "additionalProperties" || key == "unevaluatedProperties") && child.is_boolean() {
            continue;
        }
        if key == "type" {
            if let Value::Array(variants) = child {
                let mut unique: Vec<&str> = Vec::new();
                for entry in variants {
                    if let Some(name) = entry.as_str() {
                        if !unique.contains(&name) {
                            unique.push(name);
                        }
                    }
                }
                let non_null: Vec<&str> = unique
                    .iter()
                    .copied()
                    .filter(|&name| name != "null")
                    .collect();
                if non_null.len() <= 1 {
                    if let Some(single) = non_null.first().or_else(|| unique.first()) {
                        out.insert("type".to_owned(), Value::String((*single).to_owned()));
                    } else if let Some(first_raw) = variants.first() {
                        out.insert("type".to_owned(), first_raw.clone());
                    }
                } else {
                    type_alternatives = Some(
                        unique
                            .into_iter()
                            .map(|kind| json!({ "type": kind }))
                            .collect(),
                    );
                }
                continue;
            }
        }

        let sanitized_child = if SUBSCHEMA_MAP_KEYS.contains(&key.as_str()) {
            if let Value::Object(child_map) = child {
                let mut normalized = Map::with_capacity(child_map.len());
                for (name, subschema) in child_map {
                    normalized.insert(name.clone(), normalize_node(subschema));
                }
                Value::Object(normalized)
            } else {
                child.clone()
            }
        } else if SUBSCHEMA_ARRAY_KEYS.contains(&key.as_str()) {
            if let Value::Array(arr) = child {
                Value::Array(arr.iter().map(normalize_node).collect())
            } else {
                child.clone()
            }
        } else if OLLAMA_SCHEMA_VALUE_KEYS.contains(&key.as_str()) {
            normalize_node(child)
        } else {
            child.clone()
        };

        out.insert(key.clone(), sanitized_child);
    }

    if let Some(alts) = type_alternatives {
        let type_union = json!({ "anyOf": alts });
        match out.get_mut("allOf") {
            Some(Value::Array(existing)) => {
                existing.insert(0, type_union);
            }
            _ => {
                out.insert("allOf".to_owned(), Value::Array(vec![type_union]));
            }
        }
    }

    Value::Object(out)
}
