use super::{Attachment, ClientError, ErrorKind, Message, MessagePart};
use crate::context::Context;

/// ModelCogs exposes immutable parts. Keep all message metadata when replacing them.
pub(crate) fn with_parts(
    message: &Message,
    parts: impl IntoIterator<Item = MessagePart>,
) -> Message {
    let mut result = Message::from_parts(message.role.clone(), parts);
    result.key.clone_from(&message.key);
    result.usage = message.usage;
    result
}

async fn read_file(mime_type: &str, path: &str, ctx: &Context) -> Result<MessagePart, ClientError> {
    let resolved = ctx.resolve(path).map_err(|e| {
        ClientError::new(
            ErrorKind::Validation,
            format!("attachment path '{path}' is invalid: {e}"),
        )
    })?;
    let bytes = tokio::fs::read(&resolved).await.map_err(|e| {
        ClientError::new(
            ErrorKind::Validation,
            format!(
                "failed to read attachment file '{}': {e}",
                resolved.display()
            ),
        )
    })?;
    Ok(MessagePart::inline(mime_type, bytes))
}

/// Materializes each message's attachments without changing the original history.
pub(crate) async fn materialize_messages(
    messages: &[Message],
    ctx: &Context,
) -> Result<Vec<Message>, ClientError> {
    materialize_owned_messages(messages.to_vec(), ctx).await
}

/// Already materialized messages pass through without cloning text or media.
pub(crate) async fn materialize_owned_messages(
    mut messages: Vec<Message>,
    ctx: &Context,
) -> Result<Vec<Message>, ClientError> {
    for message in &mut messages {
        let mut has_files = false;
        for part in message.parts() {
            match part {
                MessagePart::Text(_)
                | MessagePart::Attachment(Attachment::Inline { .. } | Attachment::Url { .. }) => {}
                MessagePart::Attachment(Attachment::File { .. }) => has_files = true,
                _ => {
                    return Err(ClientError::new(
                        ErrorKind::UnsupportedCapability,
                        "unsupported message part",
                    ));
                }
            }
        }
        if !has_files {
            continue;
        }
        let mut parts = Vec::with_capacity(message.parts().len());
        for part in message.parts() {
            match part {
                MessagePart::Attachment(Attachment::File { mime_type, path }) => {
                    parts.push(read_file(mime_type, path, ctx).await?);
                }
                other => parts.push(other.clone()),
            }
        }
        *message = with_parts(message, parts);
    }
    Ok(messages)
}
