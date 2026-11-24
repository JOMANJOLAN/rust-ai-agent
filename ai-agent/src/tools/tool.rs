use crate::agent::ExecutionContext;
use async_openai::types::chat::{ChatCompletionTool, ChatCompletionTools, FunctionObjectArgs};
use serde_json::Value;

#[async_trait::async_trait]
pub trait Tool: Sync + Send {
    fn name(&self) -> &str;

    fn description(&self) -> &str;

    fn parameters(&self) -> Value;

    async fn execute(&self, args_json: &str, context: &ExecutionContext) -> anyhow::Result<String>;

    fn requires_confirmation(&self) -> bool {
        false
    }

    fn comfirmation_message_template(&self) -> &dyn Fn(&str, &Value) -> String {
        &|name, arguments| {
            format!(
                "The agent wants to execute '{}' with arguments: {}. Do you approve?",
                name, arguments
            )
        }
    }

    fn get_confirmation_message(&self, arguments: &Value) -> String {
        self.comfirmation_message_template()(self.name(), arguments)
    }

    fn definition(&self) -> anyhow::Result<ChatCompletionTools> {
        let function = FunctionObjectArgs::default()
            .name(self.name())
            .description(self.description())
            .parameters(self.parameters())
            .build()
            .map_err(|e| {
                anyhow::anyhow!("Failed to build tool definition for {}: {}", self.name(), e)
            })?;

        Ok(ChatCompletionTools::Function(ChatCompletionTool {
            function,
        }))
    }
}
