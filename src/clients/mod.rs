//! ModelCogs client handles, provider registration, messages and structured diagnostics.

mod attachments;
mod guidance;
#[cfg(test)]
mod tests;

pub use modelcogs::embeddings::{
    EmbeddingClient, EmbeddingRequest as EmbedRequest, EmbeddingResponse as EmbedResponse,
    EmbeddingTaskType as EmbedTaskType,
};
pub use modelcogs::llm::{
    Attachment, LlmBackend, LlmClient as Client, LlmEvent, LlmOptions as ClientOptions,
    LlmOutput as ClientOutput, LlmResponse as ClientResponse, LlmStream, Message, MessagePart,
    ResponseFormat, Role, ToolCall, ToolChoice, ToolDefinition,
};
pub use modelcogs::registry::{BuiltinProviderFactory, ProviderFactory, ProviderRegistry};
pub use modelcogs::{
    CacheControl, ErrorBody, ErrorKind, ModelError as ClientError, ModelUrl, Provider,
    ThinkingLevel, TokenUsage,
};

pub(crate) use attachments::{materialize_messages, materialize_owned_messages, with_parts};
pub(crate) use guidance::{conclusion_message, wrap_system_reminder};
