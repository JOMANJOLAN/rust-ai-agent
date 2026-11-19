use crate::agent::{ExecutionContext, ToolResultStatus};
use serde_json::Value;

#[derive(Debug, Clone, Copy)]
pub struct ToolCallView<'a> {
    pub tool_call_id: &'a str,
    pub name: &'a str,
    pub arguments: &'a Value,
}

#[derive(Debug, Clone, Copy)]
pub struct ToolResultView<'a> {
    pub tool_call_id: &'a str,
    pub name: &'a str,
    pub status: ToolResultStatus,
    pub content: &'a str,
}

#[async_trait::async_trait]
pub trait BeforeToolCallback: Send + Sync {
    async fn call(&self, context: &ExecutionContext, tool_call: ToolCallView<'_>)
    -> Option<String>;
}

#[async_trait::async_trait]
pub trait AfterToolCallback: Send + Sync {
    async fn call(
        &self,
        context: &ExecutionContext,
        tool_result: ToolResultView<'_>,
    ) -> Option<(ToolResultStatus, String)>;
}
