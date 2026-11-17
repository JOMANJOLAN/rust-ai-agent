use async_openai::{Client, config::OpenAIConfig};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::HashMap, fs, sync::OnceLock};

/// Absolute path to the model config file, resolved at compile time relative to
/// this crate's manifest directory (`ai-agent/../config/models.json`).
const MODELS_JSON_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/models.json");

#[derive(Debug, Deserialize)]
struct ModelGroup {
    models: Vec<String>,
    base_url: String,
    api_key: String,
    extra_body: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub extra_body: Option<Value>,
}

impl ModelConfig {
    pub fn client(&self) -> Client<OpenAIConfig> {
        let config = OpenAIConfig::new()
            .with_api_base(self.base_url.as_str())
            .with_api_key(self.api_key.as_str());
        Client::with_config(config)
    }
}

fn registry() -> &'static HashMap<String, ModelConfig> {
    static REGISTRY: OnceLock<HashMap<String, ModelConfig>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let json = fs::read_to_string(MODELS_JSON_PATH)
            .unwrap_or_else(|e| panic!("failed to read {MODELS_JSON_PATH}: {e}"));
        let groups: Vec<ModelGroup> = serde_json::from_str(&json)
            .unwrap_or_else(|e| panic!("failed to parse {MODELS_JSON_PATH}: {e}"));

        let mut registry = HashMap::new();
        for ModelGroup {
            models,
            base_url,
            api_key,
            extra_body,
        } in groups
        {
            for model in models {
                registry.insert(
                    model.clone(),
                    ModelConfig {
                        model,
                        base_url: base_url.clone(),
                        api_key: api_key.clone(),
                        extra_body: extra_body.clone(),
                    },
                );
            }
        }
        registry
    })
}

pub fn config_for(model: &str) -> anyhow::Result<&'static ModelConfig> {
    registry()
        .get(model)
        .ok_or_else(|| anyhow::anyhow!("model {} is not registered", model))
}

pub fn client_for(model: &str) -> anyhow::Result<Client<OpenAIConfig>> {
    config_for(model).map(ModelConfig::client)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn registry_covers_all_models_in_file() {
        if !Path::new(MODELS_JSON_PATH).exists() {
            eprintln!("skipping: {MODELS_JSON_PATH} not found");
            return;
        }

        let json = fs::read_to_string(MODELS_JSON_PATH).unwrap();
        let groups: Vec<ModelGroup> = serde_json::from_str(&json).unwrap();
        for group in groups {
            for model in group.models {
                assert!(config_for(&model).is_ok(), "missing config for {model}");
            }
        }
    }
}
