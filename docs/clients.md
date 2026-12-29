# Graph Agents and Clients

Read this when adding models, tools, memory, or MCP resources to a
Pravah workflow. For execution and persistence, start with
[graph.md](graph.md). The older trait-based agent API is available only through
[`pravah::legacy`](legacy.md).

## Streaming with an independent worker

The synchronous VM still emits `Step::Agent(request)`. A worker can opt into
ModelCogs streaming without changing the workflow definition:

```rust
let completion = executor.execute_stream(&request, |request_id, event| async move {
    publish_preview(request_id, event).await;
}).await;
runtime.resume_agent(completion)?;
```

`publish_preview` is application code accepting `Uuid` and
`pravah::clients::LlmEvent`. It must handle its own delivery failures. The worker
forwards only provisional events and awaits each callback; the terminal ModelCogs
response follows the existing durable completion path. Non-generation operations
execute normally without events. Unsupported backends return a portable failure,
never an ordinary-generation fallback. Live streams are runtime-only and cannot
be serialized or reconnected from a snapshot. See [Chat streaming](chat.md#stream-a-reply)
for cancellation and progress semantics.

## Define an Agent With a Function

Agent definitions mirror flow definitions:

```rust
use pravah::{Agent, Flow};

fn researcher(root: Agent<Question>) -> Agent<ResearchNotes> {
    root
        .model("openai:///gpt-5-mini")
        .instructions("Research carefully. Cite sources and uncertainties.")
        .tools(research_tools)
        .turn_budget(6)
        .tool_budget::<SearchRequest>(3)
        .build()
}

fn research(root: Flow<Question>) -> Flow<ResearchNotes> {
    root.agent(researcher)
}
```

`Question`, `ResearchNotes` and tool input/output types are application types.
The function's return type infers the structured output of `.build()`.
Declarative agents render input directly as JSON text; strings include JSON
quoting. The original typed input remains available to controllers.

Use `.model`, `.instructions`, `.key`, `.provider_config`, `.max_output_tokens`,
`.resources`, `.turn_budget`, `.tool_budget::<I>` and `.tool_budget_named` before
terminal `.build()`. Scalar setters replace earlier values. Invalid/repeated
budgets, malformed resources, duplicate tools and repeated controllers fail
compilation. Missing or whitespace-only models and keys are rejected.

Instructions may change on restore; already-configured invocations keep their
saved instructions. Authored settings, including the default model, must match
the graph fingerprint. Use the [runtime resolver](#switch-models-without-rebuilding)
to choose a different model for a future invocation.
Without `.key`, graph agents remain frame-local, unlike Chat's default keyed
conversation. The [budget example](../examples/graph_agent_budgets.rs) uses a
declarative function-defined agent with a deterministic provider.

For dynamic configuration, custom message rendering, memory retrieval or
attachments, keep `.configure(...)`:

```rust
use pravah::clients::Message;
use pravah::{Agent, AgentConfig, Context, Flow};

fn approval(root: Flow<Request>) -> Flow<Decision> {
    root.map(prepare).agent(reviewer).suspend::<Decision>()
}

fn reviewer(root: Agent<PreparedRequest>) -> Agent<Review> {
    root
        .tools(review_tools)
        .control(control_reviewer)
        .configure(configure_reviewer)
}

async fn configure_reviewer(
    request: PreparedRequest,
    ctx: Context,
) -> Result<AgentConfig, ConfigureError> {
    let memory = ctx.require::<ReviewMemory>()?.load(&request).await?;
    Ok(AgentConfig::new(
        "openai:///gpt-5",
        instructions(&request),
        Message::user(message(&request)),
    )
    .memory(memory))
}
```

Do not mix declarative settings with custom `.configure(...)`, or add operations
after either terminal method. These errors surface during compilation. Tools
and controllers may precede either `.build()` or `.configure(...)`.

The definition function declares structure. The asynchronous `configure`
function resolves one invocation's behavior from its owned input and `Context`.
It runs once; the resolved settings are checkpointed and reused after snapshot
restoration.

`AgentConfig` can set:

- model URL, instructions, and the initial user message;
- optional text memory;
- provider-specific JSON options;
- an optional per-request output-token cap;
- an optional stable conversation key;
- a runtime filter over prepared tools;
- selected MCP text resources.

Memory is system context, not conversation history. Configuration should do
only read-only or idempotent external work because a failed step may be retried.

## Share a conversation by key

Use `.key(...)` when later invocations should receive the same conversation:

```rust
AgentConfig::new(model, instructions, Message::user(question.text))
    .key(question.conversation_key)
```

Without a key, ordinary graph agents start a fresh session each time. With a
key, the runtime retains its conversation across call sites, subflows and `each`
children. The same key deliberately shares history even between different agent
definitions; use distinct keys for different users or conversations. Keys must
contain non-whitespace text and are otherwise preserved exactly.

History belongs to one runtime, not a global cache. Independent executions do
not share it unless supplied through `start_with_history`; a snapshot preserves
all sessions. The selected session ID is `key:` followed by the supplied key;
the entry's `agent_id` still records which graph agent produced it. A nested
invocation cannot select a conversation with an unfinished exchange and returns
`GraphError::AgentConversationBusy` before appending its input.

Chat supplies an execution-scoped default key automatically. `.key(...)` on its
builder or function-defined configuration overrides that default. Conversation
keys do not change per-message keys or carry tool budgets between invocations.

## Limit Generated Output

Use the provider-neutral setting instead of putting token-limit aliases in
`provider_config`:

```rust
AgentConfig::new(model, instructions, Message::user(question))
    .max_output_tokens(2048)
    .turn_budget(6)
```

`max_output_tokens` caps each model request, including tool-loop requests and
forced conclusion. It includes reasoning tokens where the provider counts them;
it is not a cap on the entire agent invocation or a guarantee that the prompt
fits the model's context window. `turn_budget` separately limits ordinary model
turns. With no output cap configured, ModelCogs's existing provider defaults apply.

Zero and repeated declarations produce `GraphError::AgentConfigValidation`
before activation changes history. ModelCogs validates provider-specific ranges and
rejects conflicting token-limit aliases in provider JSON. Custom client factories
must preserve the cap and use a client that honors it.

Provider-reported exhaustion returns `GraphError::AgentOutputLimit { agent,
provider }`, including during forced conclusion. Partial output is discarded,
not accepted as an answer or executed as tool calls. Pravah does not retry
automatically. The dispatch checkpoint remains retryable; any successful
pre-dispatch history preparation remains applied. Retrying an unchanged request
may hit the same cap again and incur another provider charge.

The resolved cap survives snapshot restoration. A history preparation policy
can inspect the effective cap through `request.options().max_output_tokens`.
This exposes request context, not exact token counting or strict input-budget
enforcement.

## Inspect Client Errors

Pravah uses ModelCogs's structured `ClientError`. Inspect its classification
instead of matching the former error enum variants:

```rust
use pravah::clients::{ClientError, ErrorKind};

let error = ClientError::new(ErrorKind::Validation, "A model is required.");
assert_eq!(error.kind(), ErrorKind::Validation);
```

Direct client callers can inspect provider, operation, HTTP status, request ID,
retry-after metadata and the source chain. `ErrorBody` is also re-exported under
`pravah::clients`; accessing `response_body()` is explicit because it may contain
private content. Do not log raw response bodies by default.

Graph workflows and Chat cross a serializable worker boundary. Creation and
execution failures become `GraphError::AgentFailed { source: AgentError }`.
Use the borrowed `agent_error()` accessor; diagnostics are portable values,
not the original ModelCogs Rust error or source chain:

```rust
use pravah::GraphError;

fn inspect_failure(error: &GraphError) {
    if let Some(failure) = error.agent_error() {
        let code = failure.code();
        if code == "rath" {
            let details = failure.details();
            let operation = details.and_then(|value| value.get("operation"));
            let rath = details.and_then(|value| value.get("rath"));
            let status = rath.and_then(|value| value.get("http_status"));
            // Apply application policy; inspecting private diagnostics is explicit.
        }
    }
}
```

The portable code and details key `rath` are retained for compatibility with
saved completions and existing consumers. ModelCogs diagnostics retain kind,
provider, operation, HTTP status, provider code,
request ID, retry metadata, response-body bytes and normalized nested causes
when supplied. `AgentError::message()` and `details()` may expose private content;
default Display and Debug do not. Both `Chat::send` and `send_with_key` use this
same portable failure contract, including after restoration.

Direct local integrations can still return `GraphError::AgentClient { operation,
source }`, and `client_error()` borrows that original ModelCogs error. The executor
normalizes it before returning a durable response; no nonserialized error source
travels alongside that response.

An empty tool-call batch remains `GraphError::AgentResponseValidation`, distinct
from a provider failure. Provider-reported output exhaustion still becomes
`GraphError::AgentOutputLimit`, discarding partial output. Pravah adds no automatic
retry, and an accepted failure does not redispatch after restoration. Chat's
unfinished-turn restrictions remain in effect.

## Declare and Filter Tools

A toolset function declares the complete set of tool graphs that can be
prepared with the workflow:

```rust
use pravah::{ToolFilter, Toolset};

fn review_tools(tools: Toolset) -> Toolset {
    tools.tool(read_file).flow(verify_claim)
}

async fn configure_reviewer(
    request: PreparedRequest,
    _ctx: Context,
) -> Result<AgentConfig, ConfigureError> {
    let allow_files = request.may_read_files;
    Ok(AgentConfig::new(
        "openai:///gpt-5",
        "Review the request.",
        Message::user(request.text),
    )
    .tool_filter(ToolFilter::new(move |tool| {
        tool.name() != "read_file_input" || allow_files
    })))
}
```

`ToolFilter` may capture values resolved during configuration, but it can only
select from the declared toolset. Selected tools keep their prepared order.
Duplicate tool definitions fail graph compilation.

Use `Toolset::tool(tool_fn)` for a standalone asynchronous function and
`Toolset::flow(flow_fn)` for a reusable graph flow. Tool functions have this
shape:

```rust
async fn read_file(
    request: ReadFileRequest,
    ctx: Context,
) -> Result<ReadFileResult, ToolError> {
    // ...
}
```

Tool names and input schemas come from their Rust input types. Recoverable
`ToolError` values are returned to the model as tagged tool results;
`ToolError::Fatal` ends the workflow step with an error.

## Set Simple Agent Budgets

Most applications can bound an agent loop directly in its dynamic
configuration:

```rust
Ok(AgentConfig::new(model, instructions, message)
    .turn_budget(6)
    .tool_budget::<SearchRequest>(2)
    .tool_budget::<FetchRequest>(3))
```

`turn_budget` permits that many ordinary model requests. If the final request
proposes tools instead of returning the structured output, Pravah completes
the accepted tool batch and performs one additional tool-disabled conclusion
request. A tool budget counts accepted attempts, including recoverable
failures. Rejected proposals and calls to unavailable tools do not consume it.

When a tool reaches zero it is omitted from later model requests. If a batch
contains more calls than remain, Pravah admits them in proposal order and
returns the ordinary unavailable result for the excess. Structured output,
including ModelCogs's provider-specific exit tool, remains available.

Budgets are invocation-local and survive snapshot restoration. They are hard
ceilings when combined with a custom controller. A controller can inspect
them without maintaining its own counters:

```rust
let turns = loop_.turns_remaining();
let searches = loop_.calls_remaining("search_request");
```

`Some(0)` means exhausted. `None` means unbudgeted; use
`configured_tools()` to distinguish an unknown tool name.

## Control Long Agent Loops

An optional asynchronous controller can inspect each meaningful loop boundary
and choose how execution proceeds:

```rust
use pravah::{
    AgentDecision, AgentInterventionPoint, AgentLoop, ToolFilter,
};

async fn control_reviewer(
    loop_: AgentLoop<PreparedRequest>,
    _ctx: Context,
) -> Result<AgentDecision, ControlError> {
    match loop_.point() {
        AgentInterventionPoint::AfterTools
            if loop_.metrics().repeated_results() >= 2 =>
        {
            Ok(AgentDecision::redirect()
                .guidance("Use the evidence already collected; do not repeat calls.")
                .tools(ToolFilter::new(|tool| tool.name() == "summarize_input")))
        }
        AgentInterventionPoint::AfterTools
            if loop_.metrics().consecutive_tool_rounds() >= 4 =>
        {
            Ok(AgentDecision::conclude(
                "Return the best supported structured answer now.",
            ))
        }
        _ => Ok(AgentDecision::continue_()),
    }
}
```

The controller sees typed invocation input, live history, configured and active
tools, pending calls, completed results, cumulative usage, failures, and
deterministic repetition metrics. It can continue, redirect with one-shot
guidance and another subset of the originally configured tools, force one
tool-disabled conclusion turn, suspend for application input, or abort the
step without mutation.

Changing tool visibility affects later model requests only. Accepted calls and
results already in history remain unchanged. Calls to a currently unavailable
tool are not executed; the model receives a generic recoverable result for that
turn while valid calls from the same batch continue.

Controller state and metrics are checkpointed independently of compacted
history. Restoring does not repeat a committed controller decision. See
[`graph_agent_control`](../examples/graph_agent_control.rs) for an end-to-end
example including suspension and typed resume.

## MCP Text Resources

Enable the `mcp` feature to use Streamable HTTP resource servers:

```toml
pravah = { version = "0.4.27", features = ["mcp"] }
```

Register credentials and headers on the runtime `Context`, not in the graph or
snapshot:

```rust
use pravah::{McpResourceRef, McpServer};

let ctx = Context::default().with_mcp_server(
    McpServer::new("handbook", "https://mcp.example.com")
        .bearer_token(token)
        .header("x-tenant", tenant_id),
);

let catalog = ctx.mcp_resources("handbook").await?;
```

Configuration selects concrete resource or template references with
`McpResourceRef`. Pravah preserves selection order, rejects duplicates and blob
content, and checkpoints the resolved text and provenance. Restoring the agent
therefore performs no MCP request.

See [MCP resources and agent tool filters](mcp.md) for catalog selection,
resource templates, dynamic filtering, and a complete runnable example.

## Switch Models Without Rebuilding

Keep the same declared `.model(...)` in your Chat builder or Flow agent. Install
a resolver in the `Context` you pass to Chat build/restore or the Flow executor:

```rust
use pravah::Context;

let ctx = Context::default().with_model_resolver(|declared| match declared {
    "openai:///gpt-5" => Some("openai:///gpt-5-mini".into()),
    _ => None, // Keep the declared default.
});
```

The mapping applies to all declarative agents with the matching default in that
context. Custom `.configure(...)` callbacks still choose their own models.
For a live Chat, have the callback read your application's current selection.
Keep the callback fast and nonblocking; it runs synchronously on the worker.

The configuration worker selects the model. A pending configure request that
has not run uses the worker's current selection. Once its response is recorded,
the invocation keeps that model through tool rounds and restoration. Existing
history, message keys, and application state are retained. Reattach the resolver
where future configuration runs; it is not stored in snapshots.

The resolved URL is visible on generation requests for worker routing. An
invalid replacement fails without falling back. When switching providers, make
sure the selected provider supports the existing options, tools, and conversation
history; the resolver does not translate them.

## Model URLs and Credentials

Model URLs use this form:

```text
provider:///provider-native-model-id[?param=value]
```

Examples include `openai:///gpt-5`,
`anthropic:///claude-sonnet-4-5`,
`gemini:///gemini-2.5-flash-lite`, and
`ollama:///qwen3:8b?base_url=http://localhost:11434`.

Provider credentials use their usual environment variables:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `GEMINI_API_KEY`
- `OPENROUTER_API_KEY`
- `OLLAMA_API_KEY` when required by the server

The `api_key_env` query parameter can select another environment variable.
Use `base_url` for compatible proxies or self-hosted endpoints.

## Provider Registries

Graph agents use ModelCogs's built-in providers by default. Register an application
factory on the runtime `Context` to handle a custom scheme such as `company:///model`.
From source, use a sibling ModelCogs checkout at `../modelcogs`.

```rust
use pravah::Context;
use pravah::clients::{
    Client, ClientError, ClientOptions, Provider, ProviderFactory, ProviderRegistry,
};

fn company_context(
    factory: impl ProviderFactory<ClientOptions, Client = Client> + 'static,
) -> Result<Context, ClientError> {
    let registry = ProviderRegistry::with_builtin_transports()
        .with_llm_factory(Provider::External("company".into()), factory)?;
    Ok(Context::default().with_providers(registry))
}
```

Use `ProviderRegistry::new()` to enable only explicitly registered capabilities.
Passing a built-in identity such as `Provider::OpenAi` to `with_llm_factory`
overrides just that provider's language models. A duplicate binding fails at
registration. If the selected factory rejects a request, its error is final.

Implement `ProviderFactory<ClientOptions>` with `type Client = Client` and
`async fn create(&self, model: &ModelUrl, options: ClientOptions)`. Construct
the handle with `Client::from_backend` and implement execution in `LlmBackend`.
ModelCogs custom backends receive a `&http::HeaderMap` on execution and streaming.
Construct clients with `registry.llm_with(url, options).await` and start direct
ModelCogs streams with `client.stream(&messages).await`.
The [streaming example](../examples/graph_chat_stream.rs) shows a complete
local implementation. Supply the registry again when restoring a snapshot.

## Client Layers

Legacy client layers can decorate an application factory. The following
configuration adds tracing, retries and a shared rate limit for one provider.

```rust
use pravah::Context;
use pravah::clients::{Provider, ProviderRegistry};
use pravah::legacy::{RateLimit, RateLimitLayer, RetryConfig, RetryLayer, TracingLayer};
use tokio::time::Duration;

let factory = TracingLayer.layer(my_factory);
let factory = RetryLayer::new(RetryConfig::new(2, Duration::from_millis(250)))
    .layer(factory);
let factory = RateLimitLayer::new()
    .with_limit(Provider::External("company".into()), RateLimit::new(60_000, 4))
    .layer(factory);

let providers = ProviderRegistry::with_builtin_transports()
    .with_llm_factory(Provider::External("company".into()), factory)?;
let ctx = Context::default().with_providers(providers);
```

Retry multipliers must be finite and nonnegative. Zero and fractional multipliers
are supported. Rate limits require non-zero RPM and burst values. The builders
retain these settings, and client creation returns `ErrorKind::Validation` for an
invalid policy before calling the underlying provider factory. A rate limit is
validated only when creating a client for its configured provider.

Compatibility-only `FlowRuntime` also accepts a registry through `with_providers`.
Legacy Chat client construction is asynchronous: use `.build().await?` and
`Chat::from_snapshot(snapshot).await?`. Modern Chat construction remains
synchronous, as does its snapshot restoration. Modern `send` remains asynchronous.

## Attachments

Build the initial user `Message` during configuration when it needs files,
URLs, or inline data:

```rust
use pravah::clients::Message;

let message = Message::user("Describe this image.")
    .with_file("image/png", "diagram.png");
```

For interleaved prompts, use `Message::from_parts` to specify the exact order.

```rust
use pravah::clients::{Message, MessagePart, Role};

let message = Message::from_parts(Role::User, [
    MessagePart::text("Compare these diagrams."),
    MessagePart::url("image/png", previous_url),
    MessagePart::text("Here is the revision."),
    MessagePart::inline("image/png", revised_bytes),
]);
```

Read `message.parts()` in prompt order. This replaces direct access to the
old text and attachment fields. Attachment builders append after existing
parts. To put an image before the question, pass the image part first.
Supported media and URL types depend on the provider.

Pravah resolves file paths against `Context::working_dir` during agent
configuration, keeping their positions. A restored generation uses the saved
bytes. Previously saved messages with separate text and attachments still
load in their original provider order. Use updated workers and readers before
writing new multipart conversations. Graph tool outputs remain typed JSON.

## Direct Client Usage

For one provider call without a workflow, create a client directly:

```rust
use pravah::clients::{ClientOptions, ClientOutput, Message};

let client = ClientOptions::default()
    .with_preamble("Answer concisely.")
    .create("ollama:///qwen3:8b?base_url=http://localhost:11434").await?;

match client.execute(&[Message::user("What is Rust?")]).await?.output {
    ClientOutput::Output(value) => println!("{value}"),
    ClientOutput::ToolCalls { .. } => {
        return Err(AppError::UnexpectedToolCalls);
    }
}
```

For runnable graph and legacy examples, see the [example index](../examples/README.md).
