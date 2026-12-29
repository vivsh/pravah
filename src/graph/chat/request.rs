pub(super) use crate::graph::agent::validate_resources;
use crate::graph::agent::validate_tool_names;
use crate::graph::{GraphError, McpResourceRef, Value, ValueError, from_value};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

/// Reference data supplied by the caller for the current Chat turn.
/// Supply the same values after restoring an unfinished turn to reproduce its prompt.
#[derive(Default, Clone, PartialEq, Eq)]
pub struct ChatTurnContext {
    /// Relevant recollections for this turn.
    pub memory: Option<String>,
    /// Current facts such as time, location, or conditions.
    pub environment: Option<String>,
}

impl ChatTurnContext {
    pub(crate) fn is_empty(&self) -> bool {
        nonblank(&self.memory).is_none() && nonblank(&self.environment).is_none()
    }

    pub(crate) fn render(&self, content: Option<&str>) -> Result<String, GraphError> {
        #[derive(Serialize)]
        struct ReferenceData<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            memory: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            environment: Option<&'a str>,
        }
        #[derive(Serialize)]
        struct Dispatch<'a, T> {
            #[serde(skip_serializing_if = "Option::is_none")]
            input: Option<T>,
            reference_data: ReferenceData<'a>,
        }
        let reference_data = ReferenceData {
            memory: nonblank(&self.memory),
            environment: nonblank(&self.environment),
        };
        // A standalone reference part has no input field. For one text part,
        // embed valid JSON as-is and quote ordinary text.
        match content.map(serde_json::from_str::<&RawValue>).transpose() {
            Ok(input) => serde_json::to_string(&Dispatch {
                input,
                reference_data,
            }),
            Err(_) => serde_json::to_string(&Dispatch {
                input: content,
                reference_data,
            }),
        }
        .map_err(|error| GraphError::ValueConversion {
            target: "Chat dispatch message".into(),
            reason: error.to_string(),
        })
    }
}

fn nonblank(value: &Option<String>) -> Option<&str> {
    value.as_deref().filter(|text| !text.trim().is_empty())
}

/// One Chat submission with invocation-local context and tool/resource selection.
/// Construction and serialization do not validate policy; `send` rejects invalid requests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "ChatRequest")]
pub struct ChatRequest<I, T = ()> {
    #[serde(skip)]
    pub(super) transient: Option<T>,
    pub(crate) input: I,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) key: Option<String>,
    // Retain the authored schema and decoder for snapshots written before transient memory.
    #[serde(skip_serializing, default)]
    #[schemars(!skip_serializing, skip_serializing_if = "Option::is_none")]
    pub(crate) memory: Option<String>,
    #[serde(skip)]
    pub(crate) environment: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tools: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) resources: Option<Vec<McpResourceRef>>,
}

impl<I> ChatRequest<I> {
    /// Starts a request without transient fields. The concrete default lets callers
    /// construct requests before a Chat has been selected.
    pub fn from(input: impl Into<Self>) -> Self {
        input.into()
    }

    /// Attaches an application-defined object for this turn only.
    ///
    /// The builder fixes the transient type. Wrong types fail at compile time.
    /// ```compile_fail
    /// use pravah::{Chat, ChatRequest};
    /// fn wrong_context(chat: &mut Chat<String, String, (), u32>) {
    ///     let _result = chat.submit(ChatRequest::from(String::from("hi")).transient("wrong"));
    /// }
    /// ```
    /// Serialization and validation happen at submission. Restore an unfinished turn with the same data.
    pub fn transient<T>(self, value: T) -> ChatRequest<I, T> {
        ChatRequest {
            input: self.input,
            key: self.key,
            tools: self.tools,
            resources: self.resources,
            memory: self.memory,
            environment: self.environment,
            transient: Some(value),
        }
    }
}

impl<I, T> ChatRequest<I, T> {
    /// Supplies recollections as reference data on the current user message at dispatch.
    /// Empty text is omitted. The value is excluded from history and snapshots.
    pub fn memory(mut self, memory: impl Into<String>) -> Self {
        self.memory = Some(memory.into());
        self
    }

    /// Supplies live facts as a separate reference-data section for this turn.
    /// Empty text is omitted. The value is excluded from history and snapshots.
    pub fn environment(mut self, environment: impl Into<String>) -> Self {
        self.environment = Some(environment.into());
        self
    }

    pub(super) fn take_context(&mut self) -> ChatTurnContext {
        ChatTurnContext {
            memory: self.memory.take(),
            environment: self.environment.take(),
        }
    }

    /// Selects declared tools for this invocation; an empty selection disables domain tools.
    pub fn tools(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.tools = Some(names.into_iter().map(Into::into).collect());
        self
    }

    /// Replaces configured MCP references for this invocation, including with an empty list.
    pub fn resources(mut self, resources: impl IntoIterator<Item = McpResourceRef>) -> Self {
        self.resources = Some(resources.into_iter().collect());
        self
    }

    /// Borrows the original typed input without rendering or converting it.
    pub fn input(&self) -> &I {
        &self.input
    }
    /// Borrows this invocation's memory, if supplied.
    pub fn memory_text(&self) -> Option<&str> {
        self.memory.as_deref()
    }
    /// Borrows the explicit selection; `None` preserves the configured tool filter.
    pub fn selected_tools(&self) -> Option<&[String]> {
        self.tools.as_deref()
    }
    /// Borrows resource overrides; `None` preserves configured resources.
    pub fn selected_resources(&self) -> Option<&[McpResourceRef]> {
        self.resources.as_deref()
    }

    /// Checks semantic constraints without resolving resources or mutating the execution.
    pub(super) fn validate(&self, payload: &Value) -> Result<(), GraphError> {
        let check = || -> Result<(), String> {
            if let Some(names) = &self.tools {
                let tools = payload
                    .get("tools")
                    .and_then(Value::as_array)
                    .ok_or("missing candidate tool metadata")?;
                validate_tool_names(
                    names,
                    tools
                        .iter()
                        .filter_map(|tool| tool.get("name").and_then(Value::as_str)),
                )?;
            }
            if let Some(refs) = &self.resources {
                validate_resources(refs)?;
            }
            Ok(())
        };
        check().map_err(|reason| GraphError::ChatRequestValidation { reason })
    }
}

impl<I, T> From<I> for ChatRequest<I, T> {
    fn from(input: I) -> Self {
        Self {
            input,
            key: None,
            memory: None,
            environment: None,
            transient: None,
            tools: None,
            resources: None,
        }
    }
}
impl From<&str> for ChatRequest<String> {
    fn from(value: &str) -> Self {
        Self::from(value.to_owned())
    }
}

impl ChatRequest<Value> {
    /// Decodes options without recursively copying the shared domain input.
    pub(crate) fn decode(value: &Value, typed: bool) -> Result<Self, ValueError> {
        let invalid = || ValueError::Unsupported("invalid chat request envelope".into());
        let mut fields = value.object_entries().ok_or_else(invalid)?;
        if typed
            != value
                .get("requires_transient")
                .and_then(Value::as_bool)
                .is_some()
            || fields.any(|(key, _)| match key {
                "input" | "key" | "tools" | "resources" => false,
                "requires_transient" => !typed,
                "memory" => typed,
                _ => true,
            })
        {
            return Err(invalid());
        }
        Ok(Self {
            input: value.get("input").ok_or_else(invalid)?.clone(),
            key: from_value(value.get("key").cloned().unwrap_or(Value::NULL))?,
            memory: from_value(value.get("memory").cloned().unwrap_or(Value::NULL))?,
            environment: None,
            transient: None,
            tools: from_value(value.get("tools").cloned().unwrap_or(Value::NULL))?,
            resources: from_value(value.get("resources").cloned().unwrap_or(Value::NULL))?,
        })
    }
}
