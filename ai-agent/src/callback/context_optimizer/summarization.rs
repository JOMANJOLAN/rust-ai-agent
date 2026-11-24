use crate::{
    agent::{ContentItem, ExecutionContext, event::ToolCall, llm_request::LlmRequest},
    callback::context_optimizer::find_safe_start,
    llm_router::router::client_for,
};
use async_openai::types::chat::{
    ChatCompletionRequestSystemMessageArgs, ChatCompletionRequestUserMessageArgs,
    CreateChatCompletionRequestArgs,
};
use serde_json::Value;

const PROMPT: &str = concat!(
    "You are summarizing an AI agent's work-in-progress history.\n",
    "Given the execution history below, write a short, structured summary covering:\n",
    "1) Key findings so far.\n",
    "2) Tools that were called.\n",
    "3) What remains to be done.\n",
    "Be concise - a few sentences is enough.\n\n",
    "Execution history:\n",
);

pub struct Summarization {
    pub model: String,
    pub keep_recent: usize,
}

impl Summarization {
    pub async fn apply(
        &self,
        context: &mut ExecutionContext,
        request: &mut LlmRequest,
    ) -> anyhow::Result<()> {
        if request.contents.len() <= self.keep_recent {
            return Ok(());
        }

        let Some(user_idx) = request
            .contents
            .iter()
            .position(|item| matches!(item, ContentItem::Message { role, .. } if role == "user"))
        else {
            return Ok(());
        };

        let last_summary_idx = context
            .state_mut()
            .get("last_summary_idx")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(user_idx);

        let summary_start = last_summary_idx + 1;
        let summary_end =
            find_safe_start(&request.contents, request.contents.len() - self.keep_recent);

        let to_summary = &request.contents[summary_start..summary_end];
        let history_text = format_history(&to_summary);
        let new_summary_chunk = self.generate_summary(&history_text).await?;

        let mut context_summary = context
            .state_mut()
            .get("context_summary")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_default();
        context_summary += new_summary_chunk.as_str();

        request.instructions(format!(
            "[Summary of earlier progress]\n{}",
            context_summary
        ));
        request.contents.drain(user_idx + 1..summary_end);

        context.state_mut().insert(
            "last_summary_idx".into(),
            Value::from((summary_end - 1) as u64),
        );
        context
            .state_mut()
            .insert("context_summary".into(), Value::String(context_summary));

        Ok(())
    }

    async fn generate_summary(&self, history: &str) -> anyhow::Result<String> {
        let messages = vec![
            ChatCompletionRequestSystemMessageArgs::default()
                .content(format!("{}{}", PROMPT, history))
                .build()?
                .into(),
            ChatCompletionRequestUserMessageArgs::default()
                .content("Please summarize.")
                .build()?
                .into(),
        ];

        let request = CreateChatCompletionRequestArgs::default()
            .model(&self.model)
            .messages(messages)
            .max_completion_tokens(4096_u32)
            .build()?;

        let client = client_for(&self.model)?;

        let response = client.chat().create(request).await?;

        Ok(response
            .choices
            .into_iter()
            .next()
            .and_then(|choice| choice.message.content)
            .unwrap_or_default())
    }
}

fn format_history(items: &[ContentItem]) -> String {
    items
        .iter()
        .map(|item| match item {
            ContentItem::Message { role, content } => {
                let preview = content.chars().take(500).collect::<String>();
                format!("[{}]: {}\n", role, preview)
            }
            ContentItem::ToolCall(ToolCall {
                name, arguments, ..
            }) => {
                format!("[tool call]: {}({})\n", name, arguments)
            }
            ContentItem::ToolResult { name, content, .. } => {
                let preview = content.chars().take(200).collect::<String>();
                format!("[tool result]: {} -> {}\n", name, preview)
            }
        })
        .collect()
}
