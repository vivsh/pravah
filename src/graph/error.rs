use thiserror::Error;

use super::ids::{EdgeId, HandlerKey, NodeId, VarId};

/// Graph boundary at which a ModelCogs client failed, distinct from ModelCogs's provider operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentClientOperation {
    /// Creating a client from the invocation's resolved configuration.
    Create,
    /// Executing one model request through an existing client.
    Execute,
}

impl std::fmt::Display for AgentClientOperation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Create => "creation",
            Self::Execute => "execution",
        })
    }
}

#[derive(Debug, Error)]
/// Error type for graph construction, validation, and VM execution failures.
pub enum GraphError {
    /// The pending generation needs its original out-of-band turn data.
    #[error("restore transient context before executing this generation")]
    MissingTransientContext,
    /// Application state is missing, has a different type, or fails validation.
    #[error("invalid application state: {0}")]
    ApplicationState(String),
    /// An outstanding or accepted agent operation must finish before state replacement.
    #[error("application state cannot change while an agent operation is pending")]
    ApplicationStateBusy,
    /// A malformed agent request or completion rejected before execution-state mutation.
    #[error("invalid agent operation: {0}")]
    AgentRequestValidation(String),
    /// A portable externally delivered agent failure, not an original local Rust source.
    #[error("agent operation failed")]
    AgentFailed {
        /// Serializable worker diagnostics, not an original local Rust source object.
        #[source]
        source: super::agent_request::AgentError,
    },
    /// A Chat request failed validation before accepting a submission.
    #[error("invalid chat request: {reason}")]
    ChatRequestValidation {
        /// Reason the request must be corrected before submission.
        reason: String,
    },
    /// A chat operation requires an idle application-input boundary.
    #[error(
        "chat is not ready for '{operation}'; an unfinished turn cannot accept input or state changes"
    )]
    ChatNotReady {
        /// Application operation that requires a between-turn input boundary.
        operation: &'static str,
    },

    /// An agent or tool suspended somewhere other than a chat response boundary.
    #[error("chat execution suspended inside an agent or tool; its snapshot remains available")]
    ChatSuspended,
    /// A serialized or constructed graph failed structural validation.
    #[error("graph validation failed: {0}")]
    GraphValidation(String),

    /// A restored snapshot failed VM-state validation.
    #[error("snapshot validation failed: {0}")]
    SnapshotValidation(String),

    /// A continuation belongs to a different prepared graph.
    #[error("snapshot graph fingerprint {got} does not match prepared graph {expected}")]
    GraphMismatch { expected: String, got: String },

    /// JSON input could not be decoded for the named boundary.
    #[error("failed to decode {target} JSON: {reason}")]
    JsonDecode { target: String, reason: String },

    /// A public JSON value could not be encoded for the named boundary.
    #[error("failed to encode {target} JSON: {reason}")]
    JsonEncode { target: String, reason: String },

    /// A Rust or boundary value could not enter or leave the VM value domain.
    #[error("failed to convert {target}: {reason}")]
    ValueConversion { target: String, reason: String },

    /// Runtime history could not be persisted safely.
    #[error("history persistence failed: {0}")]
    HistoryPersistence(String),

    /// History supplied to a fresh execution has invalid identities or message groups.
    #[error("history validation failed: {0}")]
    HistoryValidation(String),

    /// An application could not prepare working memory for the upcoming request.
    #[error("history compaction failed for '{session_id}': {source}")]
    HistoryCompaction {
        /// Session whose history remains unchanged.
        session_id: String,
        /// Original application error, available for inspection and downcasting.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// A history replacement or resulting message sequence is unsafe.
    #[error("history compaction is invalid for '{session_id}': {reason}")]
    HistoryCompactionValidation {
        /// Session whose history remains unchanged.
        session_id: String,
        /// Invalid index, message group, or stale observation.
        reason: String,
    },

    /// An agent's activation-time configuration function failed.
    #[error("agent configuration failed for '{agent}': {reason}")]
    AgentConfiguration { agent: String, reason: String },

    /// An agent returned an invalid resolved configuration.
    #[error("agent configuration is invalid: {0}")]
    AgentConfigValidation(String),

    /// A conversation is retained by active execution or already contains an unfinished exchange.
    #[error("agent conversation is already active")]
    AgentConversationBusy,

    /// An agent's intervention controller could not evaluate a boundary.
    #[error("agent control failed for '{agent}': {reason}")]
    AgentControl { agent: String, reason: String },

    /// An agent controller returned an invalid intervention decision.
    #[error("agent control decision is invalid: {0}")]
    AgentControlValidation(String),

    /// An application policy deliberately stopped an agent step.
    #[error("agent intervention aborted for '{agent}': {reason}")]
    AgentPolicyAbort { agent: String, reason: String },

    /// External input could not resume a suspended agent intervention.
    #[error("agent resume decision is invalid: {0}")]
    AgentResumeValidation(String),

    /// A forced final model turn did not produce structured output.
    #[error("agent conclusion failed for '{agent}': {reason}")]
    AgentConclusion { agent: String, reason: String },

    /// An LLM client failed; diagnostics are retained but omitted from Display.
    #[error("agent client {operation} failed")]
    AgentClient {
        /// Whether client creation or model execution failed.
        operation: AgentClientOperation,
        /// Original ModelCogs error; bodies and diagnostic text may contain private content.
        #[source]
        source: crate::clients::ClientError,
    },

    /// The runtime rejected a client response, rather than receiving a ModelCogs error.
    #[error("agent response is invalid: {0}")]
    AgentResponseValidation(String),

    /// The provider exhausted its generation-token cap; partial output is discarded.
    #[error("agent '{agent}' reached the output token limit for provider '{provider:?}'")]
    AgentOutputLimit {
        /// Stable identity of the agent whose request was interrupted.
        agent: String,
        /// Provider that reported output exhaustion.
        provider: crate::clients::Provider,
    },

    /// An MCP resource could not be listed, resolved, or read.
    #[error("MCP resource operation failed: {0}")]
    McpResource(String),

    /// A versioned serialized payload is incompatible with this runtime.
    #[error("unsupported {format} version {got}; expected {expected}")]
    UnsupportedVersion {
        format: &'static str,
        got: u32,
        expected: u32,
    },

    /// Graph, snapshot, or transition invariant failed.
    #[error("invalid graph: {0}")]
    Invalid(String),

    /// An edge id referenced a missing dense slot.
    #[error("missing edge: {0:?}")]
    MissingEdge(EdgeId),

    /// A node id referenced a missing dense slot.
    #[error("missing node: {0:?}")]
    MissingNode(NodeId),

    /// A variable id referenced a missing dense slot.
    #[error("missing variable: {0:?}")]
    MissingVariable(VarId),

    /// A graph referenced a handler key absent from the registry.
    #[error("missing handler: {0}")]
    MissingHandler(String),

    /// A registered handler returned a domain failure.
    #[error("handler '{key}' failed: {reason}")]
    Handler { key: HandlerKey, reason: String },

    /// A node returned the wrong number of outputs.
    #[error("node '{node}' expected {expected} output(s), got {got}")]
    OutputArity {
        node: String,
        expected: usize,
        got: usize,
    },

    /// `next()` was called while a suspend node is waiting for resume.
    #[error("runtime is suspended; resume before calling next")]
    ResumeRequired,

    /// `resume()` was called without an active suspend node.
    #[error("runtime is not suspended")]
    UnexpectedResume,

    /// No node can run and the active frame cannot exit.
    #[error("graph deadlock: {0}")]
    Deadlock(String),

    /// A continuation handler returned an invalid transition.
    #[error("continuation transition for node '{node}' is invalid: {reason}")]
    InvalidContinuationTransition { node: String, reason: String },

    /// A runtime value failed the backend's shape check.
    #[error("{label} does not match expected schema '{expected}': {value}")]
    Schema {
        label: String,
        expected: String,
        value: String,
    },

    /// Snapshot data was produced by an incompatible runtime version.
    #[error("snapshot version {got} is unsupported; expected {expected}")]
    SnapshotVersion { got: u32, expected: u32 },
}

impl GraphError {
    /// Borrows portable worker diagnostics after a durable agent completion.
    /// These retain normalized metadata, not the original local Rust source object.
    pub fn agent_error(&self) -> Option<&super::agent_request::AgentError> {
        match self {
            Self::AgentFailed { source } => Some(source),
            _ => None,
        }
    }
    /// Borrows the original ModelCogs error for client creation or execution failures.
    /// Returns None for runtime validation and the separate AgentOutputLimit error.
    /// Inspect response bodies explicitly; do not log private diagnostics by default.
    pub fn client_error(&self) -> Option<&crate::clients::ClientError> {
        match self {
            Self::AgentClient { source, .. } => Some(source),
            _ => None,
        }
    }
}
