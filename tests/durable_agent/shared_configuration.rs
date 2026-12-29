use super::*;
use pravah::{Agent, AgentConfig, AgentDecision, AgentLoop};

fn memory_agent(root: Agent<usize>) -> Agent<String> {
    root.control(memory_control).configure(configure_memory)
}

async fn memory_control(_: AgentLoop<usize>, _: Context) -> Result<AgentDecision, GraphError> {
    Ok(AgentDecision::continue_())
}

async fn configure_memory(size: usize, _: Context) -> Result<AgentConfig, GraphError> {
    Ok(
        AgentConfig::new("test:///test", "Answer", Message::user("question"))
            .memory("m".repeat(size)),
    )
}

/// Stops immediately before the first controller boundary, after durable configuration.
async fn configured(size: usize) -> Result<Chat<usize, String>, GraphError> {
    let mut chat = Chat::new(memory_agent, Context::default())?;
    chat.submit(size)?;
    loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(fetch) => {
                let response = chat.execute_agent(&fetch).await;
                chat.resume_agent(response)?;
                break;
            }
            _ => return Err(GraphError::Invalid("expected setup hook".into())),
        }
    }
    assert!(matches!(chat.next()?, ChatStep::Continue));
    Ok(chat)
}

/// Controller transitions do not allocate memory-sized copies of the resolved configuration.
#[tokio::test]
async fn controller_transition_shares_large_configuration() -> Result<(), GraphError> {
    let mut measured = Vec::new();
    for size in [1, 100_000] {
        let mut chat = configured(size).await?;
        let mut result = None;
        let counts = allocation_counter::measure(|| result = Some(chat.next()));
        assert!(matches!(result, Some(Ok(ChatStep::Agent(_)))));
        measured.push((counts.count_total, counts.bytes_total));
    }
    assert_eq!(measured.first(), measured.last());
    Ok(())
}

/// Finds the checkpoint's resolved configuration, not authored settings or history text.
fn corrupt_memory(value: &mut serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(fields) => {
            if let Some(config) = fields
                .get_mut("resolved")
                .and_then(serde_json::Value::as_object_mut)
            {
                config.insert("memory".into(), serde_json::json!(false));
                return true;
            }
            fields.values_mut().any(corrupt_memory)
        }
        serde_json::Value::Array(values) => values.iter_mut().any(corrupt_memory),
        _ => false,
    }
}

/// Skipping repeated internal decoding never skips complete configuration validation on restore.
#[tokio::test]
async fn restore_rejects_malformed_shared_configuration() -> Result<(), GraphError> {
    let chat = configured(6).await?;
    let mut snapshot = serde_json::to_value(chat.snapshot()?).map_err(codec)?;
    assert!(corrupt_memory(&mut snapshot));
    let snapshot = serde_json::from_value(snapshot).map_err(codec)?;
    assert!(
        Chat::<usize, String>::from_snapshot(memory_agent, snapshot, Context::default()).is_err()
    );
    Ok(())
}
