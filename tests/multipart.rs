//! ModelCogs parts remain ordered through configuration, dispatch and restoration.

use pravah::clients::{Message, MessagePart, Role, TokenUsage};
use pravah::testing::{ScriptedFactory, providers};
use pravah::{Agent, AgentConfig, Chat, ChatRequest, Context, GraphError};
use serde_json::json;

fn assistant(root: Agent<u8>) -> Agent<String> {
    root.configure(configure)
}

async fn configure(text_count: u8, _: Context) -> Result<AgentConfig, GraphError> {
    let mut parts = Vec::new();
    if text_count > 0 {
        parts.push(MessagePart::text("First"));
    }
    parts.push(MessagePart::inline("image/png", b"image"));
    if text_count > 1 {
        parts.push(MessagePart::text("Second"));
    }
    let message =
        Message::from_parts(Role::User, parts).with_usage(TokenUsage::new().with_input(7));
    Ok(AgentConfig::new("test:///test", "Answer", message))
}

#[derive(Debug, thiserror::Error)]
enum TestError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

#[tokio::test]
async fn context_keeps_media_in_place_and_never_enters_history() -> Result<(), TestError> {
    for count in 0..=2 {
        let factory = ScriptedFactory::new().then_output(json!("done"));
        let mut chat = Chat::new(
            assistant,
            Context::default().with_providers(providers(factory.clone())?),
        )?;
        let request = ChatRequest::from(count)
            .memory("recall-723")
            .environment("rain-941");
        let turn = chat.send_with_key(request, "scene-1").await?;
        assert_eq!(turn.output, "done");
        let saved = serde_json::to_vec(&chat.snapshot()?)?;
        let restored = Chat::<u8, String>::from_snapshot(
            assistant,
            serde_json::from_slice(&saved)?,
            Context::default(),
        )?;
        let snapshot = restored.snapshot()?;
        let original = &snapshot.history().entries()[0].message;
        let calls = factory.calls();
        let sent = &calls[0].1[0];
        for message in [sent, original] {
            assert_eq!(message.key.as_deref(), Some("scene-1"));
            assert_eq!(message.usage.and_then(|u| u.input), Some(7));
        }
        let reference = json!({"memory":"recall-723","environment":"rain-941"});
        let mut expected = serde_json::to_value(original.parts())?;
        let mut actual = serde_json::to_value(sent.parts())?;
        let index = if count == 1 {
            expected[0]["value"] = json!({"input":"First","reference_data":reference});
            0
        } else {
            expected.as_array_mut().expect("ordered parts").push(json!({
                "type":"text","value":{"reference_data":reference}
            }));
            original.parts().len()
        };
        let MessagePart::Text(payload) = &sent.parts()[index] else {
            return Err(GraphError::Invalid("expected reference data".into()).into());
        };
        actual[index]["value"] = serde_json::from_str(payload)?;
        assert_eq!(actual, expected);
        let wire = String::from_utf8_lossy(&saved);
        assert!(!wire.contains("recall-723") && !wire.contains("rain-941"));
    }
    Ok(())
}

/// ModelCogs decodes previously saved user attachments before the text.
#[test]
fn previous_message_format_preserves_user_and_tool_order() -> Result<(), TestError> {
    let attachment = json!({"type":"inline","mime_type":"image/png","data":"YQ=="});
    for (role, text_index) in [
        (json!({"role":"user"}), 1),
        (json!({"role":"tool","call_id":"lookup"}), 0),
    ] {
        let record = json!({"key":"old","role":role,"content":"hello","attachments":[attachment]});
        let message: Message = serde_json::from_value(record.clone())?;
        assert!(matches!(&message.parts()[text_index], MessagePart::Text(text) if text == "hello"));
        assert_eq!(serde_json::to_value(&message)?, record);
    }
    Ok(())
}
