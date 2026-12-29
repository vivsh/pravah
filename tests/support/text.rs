use modelcogs::llm::{Message, MessagePart};

/// Text-only fixtures must contain exactly one text part and no hidden media.
#[track_caller]
pub(crate) fn text(message: &Message) -> &str {
    let [MessagePart::Text(text)] = message.parts() else {
        panic!("expected a single text part");
    };
    text
}
