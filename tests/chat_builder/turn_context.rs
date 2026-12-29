use super::*;
use pravah::{
    ChatStep, ChatTurnContext, CompactionRequest, CompactionResult, Compactor, Flow, Toolset,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema, Serialize)]
struct Question {
    text: String,
}

fn request(text: &str, memory: &str, environment: &str) -> ChatRequest<Question> {
    ChatRequest::from(Question { text: text.into() })
        .memory(memory)
        .environment(environment)
}

fn dispatch_payload(messages: &[pravah::clients::Message]) -> Result<Value, TestError> {
    let user = messages
        .iter()
        .rfind(|msg| matches!(msg.role, Role::User))
        .ok_or(TestError::Missing("current user message"))?;
    Ok(serde_json::from_str(crate::message_fixture::text(user))?)
}

struct Trim;

#[derive(Deserialize, JsonSchema, Serialize)]
struct Search {
    query: String,
}

fn search(root: Flow<Search>) -> Flow<String> {
    root.map(|search| search.query).suspend::<String>()
}

fn waiting_tools(tools: Toolset) -> Toolset {
    tools.flow(search)
}

impl Compactor for Trim {
    type Error = serde_json::Error;

    async fn compact(
        &self,
        request: CompactionRequest<'_>,
        _: Context,
    ) -> Result<CompactionResult, Self::Error> {
        assert_eq!(
            request.options().preamble.as_deref(),
            Some("Answer briefly.")
        );
        let payload: Value = serde_json::from_str(crate::message_fixture::text(
            &request.protected()[0].message,
        ))?;
        assert!(payload["input"]["text"].is_string());
        assert!(payload["reference_data"]["memory"].is_string());
        assert!(payload["reference_data"]["environment"].is_string());
        Ok(CompactionResult {
            evict_indices: (0..request.committed().len()).collect(),
            summary: None,
        })
    }
}

/// Changing reference data preserves the preamble, typed input and protected message after trimming.
#[tokio::test]
async fn two_turns_trim_history_without_saving_reference_data() -> Result<(), TestError> {
    let factory = ScriptedFactory::new()
        .then_output(json!("one"))
        .then_output(json!("two"));
    let mut chat = Chat::builder::<Question, String>()
        .model("test:///test")
        .instructions("Answer briefly.")
        .compactor(Trim)
        .build(context(&factory)?)?;
    for (text, memory, environment) in [
        ("first", "memory-one", "env-one"),
        ("second", "memory-two", "env-two"),
    ] {
        let input = request(text, memory, environment);
        let encoded = serde_json::to_string(&input)?;
        assert!(!encoded.contains(memory) && !encoded.contains(environment));
        chat.send(input).await?;
        let saved = chat.snapshot()?;
        let encoded = serde_json::to_string(&saved)?;
        assert!(!encoded.contains(memory) && !encoded.contains(environment));
        let user = saved
            .history()
            .entries()
            .iter()
            .rfind(|entry| matches!(entry.message.role, Role::User))
            .ok_or(TestError::Missing("saved user"))?;
        assert_eq!(
            serde_json::from_str::<Value>(crate::message_fixture::text(&user.message))?,
            json!({"text": text})
        );
    }
    let calls = factory.calls();
    assert_eq!(calls[1].1.len(), 1);
    for ((_, messages), (text, memory, environment)) in calls.iter().zip([
        ("first", "memory-one", "env-one"),
        ("second", "memory-two", "env-two"),
    ]) {
        assert_eq!(
            dispatch_payload(messages)?,
            json!({"input": {"text": text}, "reference_data": {"memory": memory, "environment": environment}})
        );
    }
    Ok(())
}

/// An unfinished turn can resume with caller-provided context and keep it on tool follow-ups.
#[tokio::test]
async fn restored_tool_follow_up_uses_resupplied_context_once() -> Result<(), TestError> {
    let factory = ScriptedFactory::new()
        .then_tool_calls(vec![pravah::testing::mock_tool_call(
            "one",
            "search",
            json!({"query":"test"}),
        )])
        .then_output(json!("answer"))
        .then_output(json!("next"));
    let definition = || {
        Chat::builder::<Question, String>()
            .model("test:///test")
            .tools(waiting_tools)
    };
    let mut chat = definition().build(context(&factory)?)?;
    chat.submit_with_key(
        request("question", "private memory", "private environment"),
        "request-1",
    )?;
    loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) => {
                let response = chat.execute_agent(&work).await;
                chat.resume_agent(response)?;
            }
            ChatStep::Suspend(_) => break,
            ChatStep::Done(_) => return Err(TestError::Missing("tool suspension")),
        }
    }
    let encoded = serde_json::to_string(&chat.snapshot()?)?;
    assert!(!encoded.contains("private memory") && !encoded.contains("private environment"));
    let mut chat =
        definition().restore::<()>(serde_json::from_str(&encoded)?, context(&factory)?)?;
    chat.restore_turn_context(ChatTurnContext {
        memory: Some("private memory".into()),
        environment: Some("private environment".into()),
    })?;
    chat.resume("resumed tool output")?;
    loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) => {
                let response = chat.execute_agent(&work).await;
                chat.resume_agent(response)?;
            }
            ChatStep::Done(turn) => {
                assert_eq!(turn.output, "answer");
                break;
            }
            ChatStep::Suspend(_) => return Err(TestError::Missing("tool round completion")),
        }
    }
    chat.send(request("next", " ", "")).await?;
    let calls = factory.calls();
    assert_eq!(calls.len(), 3);
    let expected = json!({"input": {"text":"question"}, "reference_data":{"memory":"private memory", "environment":"private environment"}});
    assert_eq!(dispatch_payload(&calls[0].1)?, expected);
    assert_eq!(dispatch_payload(&calls[1].1)?, expected);
    assert!(
        calls[1]
            .1
            .iter()
            .any(|msg| matches!(msg.role, Role::Tool { .. }))
    );
    assert_eq!(dispatch_payload(&calls[2].1)?, json!({"text":"next"}));
    let encoded = serde_json::to_string(&chat.snapshot()?)?;
    assert!(!encoded.contains("private memory") && !encoded.contains("private environment"));
    Ok(())
}

#[derive(Serialize, JsonSchema)]
struct Scene {
    environment: String,
    memories: Vec<String>,
}

fn scene() -> Scene {
    Scene {
        environment: "station-742".into(),
        memories: vec!["recall-915".into()],
    }
}

fn typed() -> ChatBuilder<Question, String, (), Scene> {
    Chat::builder()
        .model("test:///test")
        .tools(waiting_tools)
        .transient::<Scene>()
        .input_schema(true)
}

fn question() -> Question {
    Question {
        text: "where?".into(),
    }
}

#[tokio::test]
async fn typed_suspended_turn_requires_resupply_before_redispatch() -> Result<(), TestError> {
    let factory = ScriptedFactory::new()
        .then_tool_calls(vec![pravah::testing::mock_tool_call(
            "one",
            "search",
            json!({"query":"test"}),
        )])
        .then_output(json!("answer"))
        .then_output(json!("two"));
    let mut chat = typed().state(7u32).build(context(&factory)?)?;
    let input = ChatRequest::from(question()).transient(scene());
    assert_eq!(
        serde_json::to_value(&input)?,
        json!({"input":{"text":"where?"}})
    );
    let result = chat.send_with_key(input, "id-1").await;
    assert!(
        matches!(result, Err(GraphError::ChatSuspended)),
        "{result:?}"
    );
    let saved = chat.snapshot()?;
    let original = &saved.history().entries()[0].message;
    assert_eq!(original.key.as_deref(), Some("id-1"));
    assert_eq!(
        crate::message_fixture::text(original),
        r#"{"text":"where?"}"#
    );
    let mut restored = typed().restore::<u32>(copies(&saved)?[0].clone(), context(&factory)?)?;
    assert_eq!(restored.get()?, 7);
    restored.resume("result")?;
    loop {
        match restored.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) => {
                if work.requires_transient() {
                    let before = serde_json::to_value(restored.snapshot()?)?;
                    let missing = restored.execute_agent(&work).await;
                    assert!(matches!(
                        restored.resume_agent(missing),
                        Err(GraphError::MissingTransientContext)
                    ));
                    assert_eq!(serde_json::to_value(restored.snapshot()?)?, before);
                    assert_eq!(factory.calls().len(), 1);
                    restored.restore_transient(scene())?;
                    assert!(restored.restore_transient(scene()).is_err());
                }
                let response = restored.execute_agent(&work).await;
                restored.resume_agent(response)?;
            }
            ChatStep::Done(turn) => {
                assert_eq!(turn.output, "answer");
                break;
            }
            ChatStep::Suspend(_) => return Err(TestError::Missing("completed turn")),
        }
    }
    restored.send(question()).await?;
    let calls = factory.calls();
    let expected = json!({"text":"where?","environment":"station-742","memories":["recall-915"]});
    assert_eq!(dispatch_payload(&calls[0].1)?, expected);
    assert_eq!(dispatch_payload(&calls[1].1)?, expected);
    assert_eq!(dispatch_payload(&calls[2].1)?, json!({"text":"where?"}));
    Ok(())
}

struct CheckTrim(&'static str);
impl Compactor for CheckTrim {
    type Error = serde_json::Error;
    async fn compact(
        &self,
        request: CompactionRequest<'_>,
        _: Context,
    ) -> Result<CompactionResult, Self::Error> {
        let schema = request
            .options()
            .input_schema
            .as_ref()
            .expect("schema enabled");
        let current: Value = serde_json::from_str(crate::message_fixture::text(
            &request.protected()[0].message,
        ))?;
        assert_eq!(request.options().preamble.as_deref(), Some(self.0));
        assert_eq!(schema["required"], json!(["text"]));
        assert_eq!(schema["properties"]["environment"]["type"], "string");
        assert!(schema.get("input").is_none());
        let validator = jsonschema::validator_for(schema).expect("valid combined schema");
        assert!(validator.is_valid(&current));
        assert!(validator.is_valid(&json!({"text":"durable only"})));
        assert!(current["memories"].is_array());
        assert!(current["environment"].is_string());
        Ok(CompactionResult {
            evict_indices: (0..request.committed().len()).collect(),
            summary: None,
        })
    }
}

#[tokio::test]
async fn typed_fields_reach_admission_but_never_history_or_store() -> Result<(), TestError> {
    let store = pravah::testing::CapturingHistoryStore::new();
    let factory = ScriptedFactory::new()
        .then_output(json!("ok"))
        .then_output(json!("ok"));
    let mut chat = typed()
        .instructions("Fixed premise")
        .compactor(CheckTrim("Fixed premise"))
        .store(store.clone())
        .build(context(&factory)?)?;
    for i in 0..2 {
        let fields = Scene {
            environment: format!("location-{i}"),
            memories: vec![format!("recalled-{i}")],
        };
        chat.send(ChatRequest::from(question()).transient(fields))
            .await?;
        let saved = chat.snapshot()?;
        let wire = serde_json::to_string(&saved)?;
        assert!(!wire.contains("location-") && !wire.contains("recalled-"));
        let calls = factory.calls();
        assert_eq!(calls[i].1.len(), 1);
        assert_eq!(
            dispatch_payload(&calls[i].1)?,
            json!({"text":"where?","environment":format!("location-{i}"),"memories":[format!("recalled-{i}")]})
        );
    }
    let records = store.all_entries();
    assert_eq!(records.len(), 4);
    for entry in records
        .iter()
        .filter(|e| matches!(e.message.role, Role::User))
    {
        assert_eq!(
            serde_json::from_str::<Value>(crate::message_fixture::text(&entry.message))?,
            json!({"text":"where?"})
        );
    }
    Ok(())
}

#[tokio::test]
async fn detached_worker_checks_data_and_accepts_recorded_completion_after_restore()
-> Result<(), TestError> {
    let factory = ScriptedFactory::new().then_output(json!("ok"));
    let mut chat = typed().build(context(&factory)?)?;
    chat.submit(ChatRequest::from(question()).transient(scene()))?;
    for snapshot in copies(&chat.snapshot()?)? {
        let mut restored = typed().restore::<()>(snapshot, context(&factory)?)?;
        restored.restore_transient(scene())?;
    }
    let work = loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) if work.requires_transient() => break work,
            ChatStep::Agent(work) => {
                let reply = chat.execute_agent(&work).await;
                chat.resume_agent(reply)?;
            }
            _ => return Err(TestError::Missing("generation")),
        }
    };
    let snapshot = chat.snapshot()?;
    let worker = pravah::AgentExecutor::new(context(&factory)?);
    let wire = serde_json::to_value(&work)?;
    assert_eq!(wire["version"], 3);
    assert!(!wire.to_string().contains("station-742"));
    let mut wrong = wire.clone();
    wrong["version"] = json!(2);
    assert!(serde_json::from_value::<pravah::AgentRequest>(wrong).is_err());
    let mut wrong = wire.clone();
    wrong["required_transient_schema"] = Value::Null;
    assert!(serde_json::from_value::<pravah::AgentRequest>(wrong).is_err());
    let mut bytes = Vec::new();
    ciborium::into_writer(&work, &mut bytes)?;
    let work: pravah::AgentRequest = ciborium::from_reader(bytes.as_slice())?;
    let failed = worker.execute(&work).await;
    assert!(matches!(
        chat.resume_agent(failed),
        Err(GraphError::MissingTransientContext)
    ));
    for data in [
        json!({}),
        json!({"environment":42,"memories":[]}),
        json!({"environment":"x","memories":[],"text":"bad"}),
    ] {
        assert!(worker.execute_with_transient(&work, &data).await.is_err());
    }
    assert!(factory.calls().is_empty());
    let completion = worker.execute_with_transient(&work, &scene()).await?;
    assert_eq!(factory.calls().len(), 1);
    assert_eq!(
        dispatch_payload(&factory.calls()[0].1)?["environment"],
        "station-742"
    );
    for saved in copies(&snapshot)? {
        let mut restored = typed().restore::<()>(saved, context(&factory)?)?;
        restored.resume_agent(completion.clone())?;
        let accepted = restored.snapshot()?;
        for saved in copies(&accepted)? {
            let mut replay = typed().restore::<()>(saved, context(&factory)?)?;
            loop {
                match replay.next()? {
                    ChatStep::Continue => {}
                    ChatStep::Done(turn) => {
                        assert_eq!(turn.output, "ok");
                        break;
                    }
                    _ => return Err(TestError::Missing("recorded generation")),
                }
            }
            assert!(replay.restore_transient(scene()).is_err());
            replay.submit(question())?;
            let mut next = typed().restore::<()>(replay.snapshot()?, context(&factory)?)?;
            assert!(next.restore_transient(scene()).is_err());
        }
    }
    assert_eq!(factory.calls().len(), 1);
    Ok(())
}

#[test]
fn contracts_reject_ambiguous_fields_and_incompatible_restore() -> Result<(), TestError> {
    #[derive(Serialize, JsonSchema)]
    struct Collision {
        #[serde(rename = "text")]
        other: String,
    }
    #[derive(Serialize, JsonSchema)]
    struct Recursive {
        next: Option<Box<Recursive>>,
    }
    let builder = || Chat::builder::<Question, String>().model("test:///test");
    assert!(
        builder()
            .transient::<Recursive>()
            .build(Context::default())
            .is_err()
    );
    assert!(
        builder()
            .transient::<Collision>()
            .build(Context::default())
            .is_err()
    );
    assert!(
        builder()
            .transient::<String>()
            .build(Context::default())
            .is_err()
    );
    assert!(
        builder()
            .transient::<std::collections::BTreeMap<String, String>>()
            .build(Context::default())
            .is_err()
    );
    assert!(
        super::builder()
            .transient::<Scene>()
            .build(Context::default())
            .is_err()
    );
    let mut chat = builder().transient::<Scene>().build(Context::default())?;
    let idle = chat.snapshot()?;
    assert!(
        builder()
            .restore::<()>(idle.clone(), Context::default())
            .is_err()
    );
    assert!(
        builder()
            .transient::<Scene>()
            .input_schema(true)
            .restore::<()>(idle.clone(), Context::default())
            .is_err()
    );
    assert!(
        chat.submit(
            ChatRequest::from(question())
                .memory("mixed")
                .transient(scene())
        )
        .is_err()
    );
    assert_eq!(
        serde_json::to_value(chat.snapshot()?)?,
        serde_json::to_value(idle)?
    );
    chat.submit(ChatRequest::from(question()).transient(scene()))?;
    let mut wire = serde_json::to_value(chat.snapshot()?)?;
    let edges = wire["state"]["frames"][0]["edges"]
        .as_array_mut()
        .ok_or(TestError::Missing("edges"))?;
    let submitted = edges
        .iter_mut()
        .find(|e| e["value"].get("requires_transient").is_some())
        .ok_or(TestError::Missing("marker"))?;
    submitted["value"]
        .as_object_mut()
        .ok_or(TestError::Missing("input"))?
        .remove("requires_transient");
    assert!(
        builder()
            .transient::<Scene>()
            .restore::<()>(serde_json::from_value(wire)?, Context::default())
            .is_err()
    );
    Ok(())
}

/// Numeric widths and nested definitions with the same name must keep separate constraints.
#[tokio::test]
async fn nested_fields_preserve_numeric_ranges_and_definition_names() -> Result<(), TestError> {
    #[derive(Serialize, Deserialize, JsonSchema)]
    #[schemars(rename = "Details")]
    struct Id {
        value: u32,
    }
    #[derive(Serialize, JsonSchema)]
    #[schemars(rename = "Details")]
    struct Temperature {
        degrees: f64,
    }
    #[derive(Serialize, Deserialize, JsonSchema)]
    struct Person {
        id: Id,
    }
    #[derive(Serialize, JsonSchema)]
    struct Facts {
        weather: Temperature,
        hour: u8,
    }
    let factory = ScriptedFactory::new().then_output(json!("response"));
    let mut chat = Chat::builder::<Person, String>()
        .model("test:///test")
        .state(4u32)
        .transient::<Facts>()
        .input_schema(true)
        .build(context(&factory)?)?;
    chat.submit(
        ChatRequest::from(Person {
            id: Id { value: 1 },
        })
        .transient(Facts {
            weather: Temperature { degrees: 32.5 },
            hour: 12,
        }),
    )?;
    let work = loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) if work.requires_transient() => break work,
            ChatStep::Agent(work) => {
                let reply = chat.execute_agent(&work).await;
                chat.resume_agent(reply)?;
            }
            _ => return Err(TestError::Missing("generation")),
        }
    };
    let wire = serde_json::to_value(&work)?;
    let validator = jsonschema::validator_for(&wire["options"]["input_schema"])
        .map_err(|_| TestError::Missing("valid generated model schema"))?;
    assert!(validator.is_valid(&json!({"id":{"value":1},"weather":{"degrees":32.5},"hour":12})));
    assert!(!validator.is_valid(&json!({"id":{"value":-1}})));
    assert!(!validator.is_valid(&json!({"id":{"value":1},"weather":{"value":42}})));
    assert!(
        chat.executor()
            .execute_with_transient(&work, &json!({"hour":256,"weather":{"degrees":2.0}}))
            .await
            .is_err()
    );
    assert!(factory.calls().is_empty());
    Ok(())
}

#[tokio::test]
async fn nested_agent_receives_only_its_own_message() -> Result<(), TestError> {
    fn lookup(root: Flow<Search>) -> Flow<String> {
        root.agent(|agent| agent.model("test:///inner").build())
    }
    let factory = ScriptedFactory::new()
        .then_tool_calls(vec![pravah::testing::mock_tool_call(
            "lookup",
            "search",
            json!({"query":"facts"}),
        )])
        .then_output(json!("looked up"))
        .then_output(json!("done"));
    let mut chat = Chat::builder::<Question, String>()
        .model("test:///outer")
        .transient::<Scene>()
        .tools(|t| t.flow(lookup))
        .build(context(&factory)?)?;
    chat.send(ChatRequest::from(question()).transient(scene()))
        .await?;
    let calls = factory.calls();
    assert_eq!(calls.len(), 3);
    assert_eq!(dispatch_payload(&calls[0].1)?["environment"], "station-742");
    assert_eq!(dispatch_payload(&calls[1].1)?, json!({"query":"facts"}));
    assert_eq!(dispatch_payload(&calls[2].1)?["environment"], "station-742");
    Ok(())
}

#[test]
fn invalid_transient_conversion_is_atomic_on_submit_and_resupply() -> Result<(), TestError> {
    #[derive(Serialize, JsonSchema)]
    struct Facts {
        score: f64,
    }
    let build = || {
        Chat::builder::<Question, String>()
            .model("test:///test")
            .transient::<Facts>()
    };
    let mut chat = build().build(Context::default())?;
    let original = serde_json::to_vec(&chat.snapshot()?)?;
    let invalid = || Facts { score: f64::NAN };
    assert!(
        chat.submit(ChatRequest::from(question()).transient(invalid()))
            .is_err()
    );
    assert_eq!(original, serde_json::to_vec(&chat.snapshot()?)?);
    chat.submit(ChatRequest::from(question()).transient(Facts { score: 2.0 }))?;
    let mut chat = build().restore::<()>(chat.snapshot()?, Context::default())?;
    let pending = serde_json::to_vec(&chat.snapshot()?)?;
    assert!(chat.restore_transient(invalid()).is_err());
    assert_eq!(pending, serde_json::to_vec(&chat.snapshot()?)?);
    chat.restore_transient(Facts { score: 2.0 })?;
    Ok(())
}

#[tokio::test]
async fn schema_only_accepts_scalar_input_and_keeps_ordinary_protocol() -> Result<(), TestError> {
    let factory = ScriptedFactory::new().then_output(json!("ok"));
    let build = || {
        Chat::builder::<u32, String>()
            .model("test:///test")
            .input_schema(true)
    };
    let mut chat = build().build(context(&factory)?)?;
    chat.submit(42)?;
    loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) => {
                assert!(!work.requires_transient());
                assert_eq!(work.version(), 2);
                if work.kind() == "generate" {
                    let wire = serde_json::to_value(&work)?;
                    assert_eq!(wire["options"]["input_schema"]["type"], "integer");
                }
                let reply = chat.execute_agent(&work).await;
                chat.resume_agent(reply)?;
            }
            ChatStep::Done(turn) => {
                assert_eq!(turn.output, "ok");
                break;
            }
            ChatStep::Suspend(_) => return Err(TestError::Missing("answer")),
        }
    }
    assert_eq!(dispatch_payload(&factory.calls()[0].1)?, json!(42));
    build().restore::<()>(chat.snapshot()?, Context::default())?;
    Ok(())
}

#[tokio::test]
async fn empty_object_is_supplied_even_with_json_tools() -> Result<(), TestError> {
    #[derive(Serialize, JsonSchema)]
    struct Empty {}
    let factory = ScriptedFactory::new().then_output(json!("ok"));
    let build = || {
        Chat::builder::<Question, String>()
            .model("test:///test")
            .transient::<Empty>()
            .tools(|tools| {
                tools.json(
                    pravah::clients::ToolDefinition::new("echo", "Echo", json!({"type":"object"})),
                    None,
                    |args, _| async move { Ok(args) },
                )
            })
    };
    let mut chat = build().build(context(&factory)?)?;
    chat.submit(ChatRequest::from(question()).transient(Empty {}))?;
    let mut chat = build().restore::<()>(chat.snapshot()?, context(&factory)?)?;
    chat.restore_transient(Empty {})?;
    loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) => {
                if work.kind() == "generate" {
                    assert!(work.requires_transient());
                }
                let reply = chat.execute_agent(&work).await;
                chat.resume_agent(reply)?;
            }
            ChatStep::Done(_) => break,
            ChatStep::Suspend(_) => return Err(TestError::Missing("answer")),
        }
    }
    assert_eq!(
        dispatch_payload(&factory.calls()[0].1)?,
        json!({"text":"where?"})
    );
    Ok(())
}

/// The original request identity, tool exchange and model survive an upgrade mid-turn.
#[tokio::test]
async fn pending_generation_from_before_typed_context_resumes() -> Result<(), TestError> {
    let old: Snapshot =
        serde_json::from_str(include_str!("fixtures/pre-transient-tool-follow-up.json"))?;
    let expected = serde_json::to_value(&old)?;
    for saved in copies(&old)? {
        let factory = ScriptedFactory::new().then_output(json!("continued"));
        let mut chat = Chat::builder::<String, String>()
            .model("test:///test")
            .tools(waiting_tools)
            .restore::<()>(saved, context(&factory)?)?;
        assert_eq!(serde_json::to_value(chat.snapshot()?)?, expected);
        let request = chat
            .pending_agent()
            .ok_or(TestError::Missing("pending generation"))?;
        assert!(!request.requires_transient());
        assert_eq!(request.version(), 2);
        let response = chat.execute_agent(request).await;
        chat.resume_agent(response)?;
        loop {
            match chat.next()? {
                ChatStep::Continue => {}
                ChatStep::Done(turn) => {
                    assert_eq!(turn.output, "continued");
                    break;
                }
                _ => return Err(TestError::Missing("recorded tool exchange")),
            }
        }
        assert_eq!(factory.calls().len(), 1);
        let snapshot = chat.snapshot()?;
        let entries = snapshot.history().entries();
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0].message.key.as_deref(), Some("req-22"));
        assert_eq!(
            crate::message_fixture::text(&entries[2].message),
            r#""done""#
        );
    }
    Ok(())
}

#[tokio::test]
async fn missing_context_precedes_store_and_compaction_and_keeps_the_original_model()
-> Result<(), TestError> {
    let factory = ScriptedFactory::new()
        .then_output(json!("done"))
        .then_output(json!("next"));
    let store = pravah::testing::CapturingHistoryStore::new();
    let build = || {
        typed()
            .store(store.clone())
            .compactor(CheckTrim("Fixed premise"))
    };
    let mut chat = build()
        .instructions("Fixed premise")
        .build(context(&factory)?)?;
    chat.submit(ChatRequest::from(question()).transient(scene()))?;
    let pending = loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) if work.requires_transient() => break work,
            ChatStep::Agent(work) => {
                let reply = chat.execute_agent(&work).await;
                chat.resume_agent(reply)?;
            }
            _ => return Err(TestError::Missing("marked generation")),
        }
    };
    let saved = chat.snapshot()?;
    let mut corrupt = serde_json::to_value(&saved)?;
    corrupt["state"]["waiting"]["request"]["required_transient_schema"] = json!({"type":"object"});
    assert!(
        build()
            .restore::<()>(serde_json::from_value(corrupt)?, context(&factory)?)
            .is_err()
    );
    let mut chat = build().instructions("New premise").restore::<()>(
        saved,
        context(&factory)?.with_model_resolver(|_| Some("test:///replacement".into())),
    )?;
    let response = chat.execute_agent(&pending).await;
    assert!(matches!(
        chat.resume_agent(response),
        Err(GraphError::MissingTransientContext)
    ));
    assert!(store.all_entries().is_empty());
    assert!(factory.calls().is_empty());
    assert_eq!(chat.pending_agent().map(|r| r.id()), Some(pending.id()));
    chat.restore_transient(scene())?;
    let reply = chat.execute_agent(&pending).await;
    chat.resume_agent(reply)?;
    loop {
        match chat.next()? {
            ChatStep::Continue => {}
            ChatStep::Agent(work) => {
                let reply = chat.execute_agent(&work).await;
                chat.resume_agent(reply)?;
            }
            ChatStep::Done(_) => break,
            _ => return Err(TestError::Missing("complete turn")),
        }
    }
    assert_eq!(store.all_entries().len(), 2);
    let mut chat = chat.with_compactor(CheckTrim("New premise"));
    chat.send(ChatRequest::from(question()).transient(scene()))
        .await?;
    let calls = factory.calls();
    assert_eq!(calls[0].0, "test:///test");
    assert_eq!(calls[1].0, "test:///replacement");
    Ok(())
}
