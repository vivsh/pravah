use pravah::clients::{Client, ClientOptions, Provider, ProviderFactory, ProviderRegistry};
use std::sync::Arc;

/// Apply the same LLM override to every canonical provider with other capabilities disabled.
pub(super) fn builtin_llms(
    factory: impl ProviderFactory<ClientOptions, Client = Client> + 'static,
) -> ProviderRegistry {
    let shared = Arc::new(factory);
    let mut registry = ProviderRegistry::new();
    for provider in Provider::builtins() {
        registry = registry
            .with_llm_factory(provider, shared.clone())
            .expect("unique built-in scheme");
    }
    registry
}
