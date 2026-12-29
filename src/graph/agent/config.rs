use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use schemars::JsonSchema;

mod selection;
pub(crate) use selection::{validate_resources, validate_tool_names};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::clients::{Message, ToolDefinition};

use super::AgentToolPayload;

/// Builds the canonical model-facing definition used by tools and budgets.
pub(super) fn agent_tool_definition<T: JsonSchema>() -> Result<ToolDefinition, String> {
    crate::tools::tool_definition::<T>()
}

/// Returns the canonical identity for a tool input type.
pub(crate) fn agent_tool_identity<T: JsonSchema>() -> Result<String, String> {
    agent_tool_definition::<T>().map(|definition| definition.name)
}

/// Read-only metadata presented to a runtime tool filter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolInfo {
    name: String,
    description: String,
    parameters: JsonValue,
}

impl ToolInfo {
    pub(crate) fn from_payload(payload: &AgentToolPayload) -> Self {
        Self {
            name: payload.name.clone(),
            description: payload.description.clone(),
            parameters: payload.parameters.clone(),
        }
    }

    /// Returns the model-facing tool name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the model-facing tool description.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Returns the tool input JSON Schema.
    pub fn parameters(&self) -> &JsonValue {
        &self.parameters
    }
}

/// Runtime predicate selecting from an agent's statically prepared tools.
#[derive(Clone)]
pub struct ToolFilter {
    kind: ToolFilterKind,
}

#[derive(Clone)]
enum ToolFilterKind {
    Predicate(Arc<dyn Fn(&ToolInfo) -> bool + Send + Sync>),
    Names(Vec<String>),
}

impl fmt::Debug for ToolFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("ToolFilter").finish_non_exhaustive()
    }
}

impl Default for ToolFilter {
    fn default() -> Self {
        Self::all()
    }
}

impl ToolFilter {
    /// Selects every statically prepared tool.
    pub fn all() -> Self {
        Self::new(|_| true)
    }

    /// Builds a filter for activation-time or intervention-time tool selection.
    pub fn new(predicate: impl Fn(&ToolInfo) -> bool + Send + Sync + 'static) -> Self {
        Self {
            kind: ToolFilterKind::Predicate(Arc::new(predicate)),
        }
    }

    pub(crate) fn allows(&self, tool: &AgentToolPayload) -> bool {
        match &self.kind {
            ToolFilterKind::Predicate(predicate) => predicate(&ToolInfo::from_payload(tool)),
            ToolFilterKind::Names(names) => names.contains(&tool.name),
        }
    }

    /// Selects explicit tool names; activation rejects duplicate or undeclared names.
    /// Prepared declaration order determines exposure, not the supplied name order.
    pub fn only(names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            kind: ToolFilterKind::Names(names.into_iter().map(Into::into).collect()),
        }
    }

    pub(crate) fn validate_names<'a>(
        &self,
        candidates: impl IntoIterator<Item = &'a str>,
    ) -> Result<(), String> {
        match &self.kind {
            ToolFilterKind::Names(names) => validate_tool_names(names, candidates),
            ToolFilterKind::Predicate(_) => Ok(()),
        }
    }
}

/// Reference to one text resource exposed by a configured MCP server.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct McpResourceRef {
    server: String,
    uri: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    arguments: BTreeMap<String, String>,
}

impl McpResourceRef {
    /// Selects a concrete resource URI from a configured server.
    pub fn new(server: impl Into<String>, uri: impl Into<String>) -> Self {
        Self {
            server: server.into(),
            uri: uri.into(),
            arguments: BTreeMap::new(),
        }
    }

    /// Selects a resource-template URI with deterministic string arguments.
    pub fn template(
        server: impl Into<String>,
        uri: impl Into<String>,
        arguments: BTreeMap<String, String>,
    ) -> Self {
        Self {
            server: server.into(),
            uri: uri.into(),
            arguments,
        }
    }

    /// Returns the configured MCP server identifier.
    pub fn server(&self) -> &str {
        &self.server
    }

    /// Returns the concrete or template resource URI.
    pub fn uri(&self) -> &str {
        &self.uri
    }

    /// Returns resource-template arguments in deterministic key order.
    pub fn arguments(&self) -> &BTreeMap<String, String> {
        &self.arguments
    }
}

/// Dynamic settings resolved once when an agent invocation starts.
#[derive(Clone)]
pub struct AgentConfig {
    pub(crate) model: String,
    pub(crate) instructions: String,
    pub(crate) message: Message,
    pub(crate) memory: Option<String>,
    pub(crate) provider_config: Option<JsonValue>,
    pub(crate) max_output_tokens: Option<u32>,
    pub(crate) key: Option<String>,
    pub(crate) tool_filter: ToolFilter,
    pub(crate) resources: Vec<McpResourceRef>,
    pub(crate) turn_budget: Option<u32>,
    pub(crate) tool_budgets: Vec<RequestedToolBudget>,
    pub(crate) budget_errors: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize, JsonSchema)]
pub(crate) struct RequestedToolBudget {
    pub(crate) name: String,
    pub(crate) limit: u32,
}

impl AgentConfig {
    /// Creates the required model, instructions, and initial user message.
    pub fn new(
        model: impl Into<String>,
        instructions: impl Into<String>,
        message: Message,
    ) -> Self {
        Self {
            model: model.into(),
            instructions: instructions.into(),
            message,
            memory: None,
            provider_config: None,
            max_output_tokens: None,
            key: None,
            tool_filter: ToolFilter::all(),
            resources: Vec::new(),
            turn_budget: None,
            tool_budgets: Vec::new(),
            budget_errors: Vec::new(),
        }
    }

    /// Adds invocation-specific text memory outside conversation history.
    pub fn memory(mut self, memory: impl Into<String>) -> Self {
        self.memory = Some(memory.into());
        self
    }

    /// Sets opaque provider-specific configuration passed through to ModelCogs.
    pub fn provider_config(mut self, config: impl Into<JsonValue>) -> Self {
        self.provider_config = Some(config.into());
        self
    }

    /// Caps generated tokens per model request, including forced conclusion.
    ///
    /// Includes reasoning tokens where the provider counts them. Zero or repeated
    /// declarations fail activation with `GraphError::AgentConfigValidation`.
    /// ModelCogs validates provider-specific restrictions and reports exhaustion as
    /// `GraphError::AgentOutputLimit`; truncated output is never a successful answer.
    /// This is independent of the agent's turn budget and the input context size.
    pub fn max_output_tokens(mut self, tokens: u32) -> Self {
        if tokens == 0 {
            self.budget_errors
                .push("agent max output tokens must be positive".into());
        } else if self.max_output_tokens.replace(tokens).is_some() {
            self.budget_errors
                .push("agent max output tokens may only be declared once".into());
        }
        self
    }

    /// Selects a conversation shared across invocations and child flows in this runtime.
    ///
    /// The key must contain non-whitespace text and is preserved exactly. Omission
    /// creates a fresh conversation. Select a distinct key for each user/thread;
    /// this is independent of the initial message's correlation key.
    pub fn key(mut self, key: impl Into<String>) -> Self {
        self.key = Some(key.into());
        self
    }

    /// Selects a runtime subset of the statically prepared toolset.
    pub fn tool_filter(mut self, filter: ToolFilter) -> Self {
        self.tool_filter = filter;
        self
    }

    /// Selects MCP text resources to resolve before the first model turn.
    pub fn resources(mut self, resources: impl IntoIterator<Item = McpResourceRef>) -> Self {
        self.resources = resources.into_iter().collect();
        self
    }

    /// Limits ordinary model dispatches before one forced conclusion turn.
    pub fn turn_budget(mut self, turns: u32) -> Self {
        if turns == 0 {
            self.budget_errors
                .push("agent turn budget must be positive".into());
        } else if self.turn_budget.replace(turns).is_some() {
            self.budget_errors
                .push("agent turn budget may only be declared once".into());
        }
        self
    }

    /// Limits accepted calls for an explicit declared tool name, including JSON aliases.
    /// Zero, duplicate or unknown names fail activation; counters remain checkpoint-owned.
    pub fn tool_budget_named(mut self, name: impl Into<String>, calls: u32) -> Self {
        let name = name.into();
        if calls == 0 || self.tool_budgets.iter().any(|budget| budget.name == name) {
            self.budget_errors
                .push(format!("invalid or repeated tool budget for '{name}'"));
        } else {
            self.tool_budgets
                .push(RequestedToolBudget { name, limit: calls });
        }
        self
    }

    /// Limits accepted calls for the tool identified by input type `I`.
    pub fn tool_budget<I: JsonSchema>(mut self, calls: u32) -> Self {
        let name = match agent_tool_identity::<I>() {
            Ok(name) => name,
            Err(error) => {
                self.budget_errors.push(error);
                return self;
            }
        };
        if calls == 0 {
            self.budget_errors
                .push(format!("tool budget for '{name}' must be positive"));
        } else if self.tool_budgets.iter().any(|budget| budget.name == name) {
            self.budget_errors.push(format!(
                "tool budget for '{name}' may only be declared once"
            ));
        } else {
            self.tool_budgets
                .push(RequestedToolBudget { name, limit: calls });
        }
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ResolvedAgentConfig {
    pub model: String,
    pub instructions: String,
    pub memory: Option<String>,
    pub provider_config: Option<JsonValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    pub tools: Vec<String>,
    pub resources: Vec<ResolvedResource>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ResolvedResource {
    pub server: String,
    pub uri: String,
    pub text: String,
}
