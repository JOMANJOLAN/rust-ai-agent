use crate::{
    agent::ExecutionContext,
    tools::{image_analyze::execute::analyze_image, tool::Tool},
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::convert::identity;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AnalyzeImageArgs {
    pub file_path: String,
    pub query: String,
}

pub struct AnalyzeImageTool {
    model: String,
}

impl AnalyzeImageTool {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
        }
    }
}

#[async_trait::async_trait]
impl Tool for AnalyzeImageTool {
    fn name(&self) -> &str {
        "analyze_image"
    }

    fn description(&self) -> &str {
        "Analyze an image file with a vision model to answer a question about what it shows."
    }

    fn parameters(&self) -> Value {
        serde_json::to_value(schemars::schema_for!(AnalyzeImageArgs))
            .expect("Schema is always serializable.")
    }

    async fn execute(
        &self,
        args_json: &str,
        _context: &ExecutionContext,
    ) -> anyhow::Result<String> {
        let args = serde_json::from_str::<AnalyzeImageArgs>(args_json)?;
        Ok(analyze_image(&args.file_path, &args.query, &self.model)
            .await
            .map_or_else(|err| format!("Error: {}", err), identity))
    }
}
