//! Serializable schema contracts and transient turn data have separate lifetimes.
use super::{ChatRequest, ChatTurnContext, GraphError, Value};
use crate::clients::{Message, MessagePart, with_parts};
use crate::graph::{McpResourceRef, from_value, to_value};
use schemars::{JsonSchema, generate::SchemaSettings};
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use std::any::TypeId;

/// Only the presence bit crosses the VM boundary. Keep the original ChatRequest
/// schema on ordinary graphs so their authored fingerprints remain stable.
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Submission<I> {
    input: I,
    #[serde(skip_serializing_if = "Option::is_none")]
    key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resources: Option<Vec<McpResourceRef>>,
    requires_transient: bool,
}

impl<I> Submission<I> {
    pub(super) fn into_request(self) -> ChatRequest<I> {
        ChatRequest {
            input: self.input,
            key: self.key,
            tools: self.tools,
            resources: self.resources,
            memory: None,
            environment: None,
            transient: None,
        }
    }

    pub(super) fn new<T>(request: ChatRequest<I, T>, requires_transient: bool) -> Self {
        Self {
            input: request.input,
            key: request.key,
            tools: request.tools,
            resources: request.resources,
            requires_transient,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChatInputContract {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transient_schema: Option<Json>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_schema: Option<Json>,
}

pub(super) fn enabled<T: 'static>() -> bool {
    TypeId::of::<T>() != TypeId::of::<()>()
}

impl ChatInputContract {
    pub(super) fn build<I: JsonSchema, T: JsonSchema + 'static>(
        transmit: bool,
    ) -> Result<Option<Self>, GraphError> {
        if !enabled::<T>() && !transmit {
            return Ok(None);
        }
        let settings = SchemaSettings::default()
            .for_serialize()
            .with_transform(numeric_constraints);
        // Keep the input's definition namespace. Inlining the extra fields avoids
        // aliasing unrelated nested types with identical Schemars names.
        let mut input = settings
            .clone()
            .into_generator()
            .into_root_schema_for::<I>()
            .to_value();
        let transient_schema = if enabled::<T>() {
            let mut schema = settings
                .with(|settings| settings.inline_subschemas = true)
                .into_generator()
                .into_root_schema_for::<T>()
                .to_value();
            let extra = declared_fields(&mut schema, "transient")?;
            let existing = declared_fields(&mut input, "input")?;
            if let Some(key) = extra.keys().find(|key| existing.contains_key(*key)) {
                return Err(GraphError::GraphValidation(format!(
                    "overlapping Chat field '{key}'"
                )));
            }
            if transmit {
                existing.extend(extra.clone());
                input["additionalProperties"] = Json::Bool(false);
            }
            schema["additionalProperties"] = Json::Bool(false);
            Some(schema)
        } else {
            None
        };
        if transmit {
            crate::graph::agent::compile_local(&input).map_err(GraphError::GraphValidation)?;
        }
        Ok(Some(Self {
            transient_schema,
            model_schema: transmit.then_some(input),
        }))
    }
}

/// Schemars labels Rust numeric widths with nonstandard format strings.
/// Use JSON Schema bounds for integers, including at the detached worker boundary.
fn numeric_constraints(schema: &mut schemars::Schema) {
    schemars::transform::transform_subschemas(&mut numeric_constraints, schema);
    let kind = schema.get("type").and_then(|ty| match ty {
        Json::Array(types) => types
            .iter()
            .find_map(|ty| ty.as_str().filter(|name| *name != "null")),
        _ => ty.as_str(),
    });
    let format = schema.get("format").and_then(Json::as_str);
    let (min, max) = match (kind, format) {
        (Some("number"), Some("float" | "double")) => {
            schema.remove("format");
            return;
        }
        (Some("integer"), Some("int8")) => (Json::from(i8::MIN), Json::from(i8::MAX)),
        (Some("integer"), Some("int16")) => (Json::from(i16::MIN), Json::from(i16::MAX)),
        (Some("integer"), Some("int32")) => (Json::from(i32::MIN), Json::from(i32::MAX)),
        (Some("integer"), Some("int64" | "int")) => (Json::from(i64::MIN), Json::from(i64::MAX)),
        (Some("integer"), Some("uint8")) => (Json::from(0), Json::from(u8::MAX)),
        (Some("integer"), Some("uint16")) => (Json::from(0), Json::from(u16::MAX)),
        (Some("integer"), Some("uint32")) => (Json::from(0), Json::from(u32::MAX)),
        (Some("integer"), Some("uint64" | "uint")) => (Json::from(0), Json::from(u64::MAX)),
        _ => return,
    };
    schema.remove("format");
    let object = schema.ensure_object();
    object.entry("minimum").or_insert(min);
    object.entry("maximum").or_insert(max);
}

// Schemars omits `properties` for a struct with no fields.
fn declared_fields<'a>(
    schema: &'a mut Json,
    label: &str,
) -> Result<&'a mut serde_json::Map<String, Json>, GraphError> {
    let invalid = || {
        GraphError::GraphValidation(format!(
            "{label} must declare a JSON object with fixed top-level fields"
        ))
    };
    let root = schema.as_object_mut().ok_or_else(invalid)?;
    if root.get("type").and_then(Json::as_str) != Some("object")
        || root.get("additionalProperties").is_some_and(|v| v != false)
        || root.keys().any(|key| {
            !matches!(
                key.as_str(),
                "type"
                    | "$schema"
                    | "$defs"
                    | "title"
                    | "description"
                    | "properties"
                    | "required"
                    | "additionalProperties"
                    | "examples"
                    | "default"
                    | "deprecated"
            )
        })
    {
        return Err(invalid());
    }
    root.entry("properties")
        .or_insert_with(|| Json::Object(Default::default()))
        .as_object_mut()
        .ok_or_else(invalid)
}

/// Check the actual serialized keys too, since custom serializers can diverge from their schemas.
pub(super) fn validate_fields(submission: &Value, payload: &Value) -> Result<(), GraphError> {
    let mut input = submission
        .get("input")
        .and_then(Value::object_entries)
        .ok_or_else(|| GraphError::ChatRequestValidation {
            reason: "typed Chat input must be an object".into(),
        })?;
    let reserved = transient_schema(payload)
        .and_then(|schema| schema.get("properties"))
        .ok_or_else(|| GraphError::GraphValidation("missing transient field schema".into()))?;
    if input.any(|(name, _)| reserved.get(name).is_some()) {
        return Err(GraphError::ChatRequestValidation {
            reason: "input uses a reserved transient field".into(),
        });
    }
    Ok(())
}

pub(crate) fn transient_schema(payload: &Value) -> Option<&Value> {
    let contract = payload.get("chat_input")?;
    payload.get("agent_id")?;
    payload.get("output_schema")?;
    contract.get("transient_schema")
}

pub(crate) fn compile_transient(schema: &Value) -> Result<jsonschema::Validator, GraphError> {
    let mut json: Json =
        from_value(schema.clone()).map_err(|e| GraphError::GraphValidation(e.to_string()))?;
    declared_fields(&mut json, "transient")?;
    if json.get("additionalProperties") != Some(&Json::Bool(false)) {
        return Err(GraphError::GraphValidation("open transient object".into()));
    }
    crate::graph::agent::compile_local(&json).map_err(GraphError::GraphValidation)
}

pub(crate) enum TurnData {
    Reference(ChatTurnContext),
    Fields(Value),
}

impl TurnData {
    pub(crate) fn fields<T: Serialize>(
        data: T,
        validator: &jsonschema::Validator,
    ) -> Result<Self, GraphError> {
        let fields = to_value(data).map_err(|error| GraphError::ValueConversion {
            target: "Chat transient fields".into(),
            reason: error.to_string(),
        })?;
        let json: Json =
            from_value(fields.clone()).map_err(|e| GraphError::ChatRequestValidation {
                reason: e.to_string(),
            })?;
        if !json.is_object() || !validator.is_valid(&json) {
            return Err(GraphError::ChatRequestValidation {
                reason: "transient fields do not match the declared schema".into(),
            });
        }
        Ok(Self::Fields(fields))
    }

    /// Enrich only the dispatch copy. A multipart prompt has no implicit
    /// primary text when it contains several text parts or none at all.
    pub(crate) fn render(&self, message: &Message) -> Result<Message, GraphError> {
        let mut texts = message
            .parts()
            .iter()
            .enumerate()
            .filter_map(|(index, part)| match part {
                MessagePart::Text(text) => Some((index, text.as_str())),
                _ => None,
            });
        let (index, content) = match (texts.next(), texts.next()) {
            (Some((index, text)), None) => (index, Some(text)),
            _ => (message.parts().len(), None),
        };
        let rendered = match self {
            Self::Reference(context) => context.render(content)?,
            Self::Fields(fields) => {
                let text = content.ok_or_else(|| {
                    GraphError::AgentRequestValidation(
                        "typed Chat requires one JSON text part".into(),
                    )
                })?;
                merge_fields(text, fields)?
            }
        };
        let (before, rest) = message.parts().split_at(index);
        let parts = before
            .iter()
            .cloned()
            .chain(std::iter::once(MessagePart::text(rendered)))
            .chain(rest.iter().skip(1).cloned());
        Ok(with_parts(message, parts))
    }
}

fn merge_fields(content: &str, fields: &Value) -> Result<String, GraphError> {
    let input: Value = serde_json::from_str(content)
        .map_err(|_| GraphError::AgentRequestValidation("invalid JSON Chat input".into()))?;
    let entries = input
        .object_entries()
        .ok_or_else(|| GraphError::AgentRequestValidation("expected Chat object".into()))?;
    let extra = fields
        .object_entries()
        .ok_or_else(|| GraphError::AgentRequestValidation("expected transient object".into()))?;
    let merged = Value::object(
        entries
            .chain(extra)
            .map(|(key, value)| (key, value.clone())),
    )
    .map_err(|_| GraphError::AgentRequestValidation("duplicate Chat field".into()))?;
    serde_json::to_string(&merged).map_err(|e| GraphError::AgentRequestValidation(e.to_string()))
}
