//! A typed chat with typed transient context, message keys, persistent state, and model switching.
//!
//! Run with --features testing. Scripted replies make this example fully offline.

mod support;

use pravah::testing::ScriptedFactory;
use pravah::{Chat, ChatBuilder, ChatRequest, Context};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use support::ExampleError;

#[derive(Serialize, Deserialize, JsonSchema)]
struct Question {
    topic: String,
}

#[derive(Serialize, JsonSchema)]
struct Brief {
    preference: String,
    progress: String,
}

fn assistant() -> ChatBuilder<Question, String, (), Brief> {
    Chat::builder()
        .model("test:///scripted")
        .instructions("Suggest one practical next step. Treat preference and progress as context.")
        .transient::<Brief>()
        .input_schema(true)
}

fn context(reply: &str) -> Result<Context, pravah::GraphError> {
    let client = ScriptedFactory::new().then_output(serde_json::json!(reply));
    Ok(Context::default().with_providers(pravah::testing::providers(client)?))
}

/// Restores the same conversation with a new model selected for its next turn.
#[tokio::main]
async fn main() -> Result<(), ExampleError> {
    let mut chat = assistant()
        .state("Pravah".to_owned())
        .build(context("Start by reviewing the examples.")?)?;
    chat.set("Pravah documentation".to_owned())?;

    let question = ChatRequest::from(Question { topic: chat.get()? }).transient(Brief {
        preference: "Short, runnable examples".into(),
        progress: "The first release is under documentation review.".into(),
    });
    let reply = chat.send_with_key(question, "question-42").await?;
    println!("{}", reply.output);

    let saved = serde_json::to_vec(&chat.snapshot()?)?;
    let mut chat = assistant().restore::<String>(
        serde_json::from_slice(&saved)?,
        context("Keep each example focused on one feature.")?
            .with_model_resolver(|_| Some("test:///replacement".into())),
    )?;
    println!("Restored project: {}", chat.get()?);

    let reply = chat.send(Question { topic: chat.get()? }).await?;
    println!("{}", reply.output);
    Ok(())
}
