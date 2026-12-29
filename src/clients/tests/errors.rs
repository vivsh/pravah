use crate::Context;
use crate::clients::{ClientError, ErrorKind, Message, Provider, materialize_messages};

/// ModelCogs diagnostics remain inspectable through Pravah's client namespace without a wrapper.
#[test]
fn structured_error_metadata_and_causes_are_accessible() {
    let error = ClientError::new(ErrorKind::Transport, "request failed")
        .with_context(Provider::OpenAi, "llm.execute")
        .with_source(ClientError::new(ErrorKind::Timeout, "deadline exceeded"));
    assert_eq!(error.kind(), ErrorKind::Transport);
    assert_eq!(error.provider(), Some(&Provider::OpenAi));
    assert_eq!(error.operation(), Some("llm.execute"));
    assert_eq!(
        error.source().map(ClientError::kind),
        Some(ErrorKind::Timeout)
    );
    assert!(error.response_body().is_none());
}

/// Local attachment failures use structured validation errors before any provider call.
#[tokio::test]
async fn invalid_attachment_paths_are_validation_errors() {
    let message = Message::user("question").with_file("text/plain", "../outside-context.txt");
    let result = materialize_messages(&[message], &Context::default()).await;
    assert!(matches!(result, Err(error) if error.kind() == ErrorKind::Validation));
}

/// Plain text and already resolved media reuse the owned buffers.
#[tokio::test]
async fn materialized_parts_keep_their_storage() -> Result<(), ClientError> {
    let messages = vec![
        Message::user("hello"),
        Message::user("image").with_inline("image/png", b"data"),
    ];
    let locations = messages
        .iter()
        .map(|msg| msg.parts().as_ptr())
        .collect::<Vec<_>>();
    let result = crate::clients::materialize_owned_messages(messages, &Context::default()).await?;
    assert!(
        locations
            .into_iter()
            .eq(result.iter().map(|msg| msg.parts().as_ptr()))
    );
    Ok(())
}
