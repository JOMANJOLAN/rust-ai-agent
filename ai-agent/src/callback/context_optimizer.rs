use crate::agent::{
    ContentItem, ExecutionContext,
    event::ToolCall,
    llm_request::{BeforeLlmCallback, LlmRequest},
};
use std::collections::HashSet;

// sub mod
use compaction::Compaction;
use summarization::Summarization;

pub struct ContextOptimizer {
    pub model: String,
    pub token_threshold: usize,

    pub enable_compaction: bool,
    pub compation_keep_recent: usize,

    pub enable_summarization: bool,
    pub summarization_keep_recent: usize,
}

impl ContextOptimizer {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            token_threshold: 20_000,
            enable_compaction: true,
            compation_keep_recent: 4,
            enable_summarization: true,
            summarization_keep_recent: 5,
        }
    }
}

#[async_trait::async_trait]
impl BeforeLlmCallback for ContextOptimizer {
    async fn call(&self, context: &mut ExecutionContext, request: &mut LlmRequest) {
        let before = count_tokens(&self.model, request);

        if before < self.token_threshold {
            return;
        }

        tracing::info!(
            "ContextOptimizer: {} tokens >= threshold {}, optimizing...",
            before,
            self.token_threshold
        );

        if self.enable_compaction {
            Compaction {
                keep_recent: self.compation_keep_recent,
            }
            .apply(request);
            let after = count_tokens(&self.model, request);
            tracing::info!(
                "ContextOptimizer: compaction brought it to {} tokens.",
                after
            );
            if after < self.token_threshold {
                return;
            }
        }

        if self.enable_summarization {
            match (Summarization {
                model: self.model.clone(),
                keep_recent: self.summarization_keep_recent,
            })
            .apply(context, request)
            .await
            {
                Ok(()) => {
                    let after = count_tokens(&self.model, request);
                    tracing::info!(
                        "ContextOptimizer: summarization brought it to {} tokens.",
                        after
                    );

                    if after < self.token_threshold {
                        return;
                    }
                }
                Err(err) => tracing::warn!("Summarization skipped: {}", err),
            }
        }
    }
}

pub fn count_tokens(_model: &str, request: &LlmRequest) -> usize {
    // byte pair encoding
    // cl100k base 是估算，并不精准
    let bpe = tiktoken_rs::cl100k_base()
        .expect("tiktoken should always resolve to the cl100k_base encoding");

    let mut total = 0;

    for instruction in &request.instructions {
        // 4 是给每条消息估算的格式开销，比如角色标记、分隔符
        total += 4 + bpe.encode_ordinary(instruction).len();
    }

    for content in &request.contents {
        total += 4 + match content {
            ContentItem::Message { content, .. } => bpe.encode_ordinary(content).len(),
            ContentItem::ToolCall(ToolCall {
                name, arguments, ..
            }) => {
                bpe.encode_ordinary(name).len() + bpe.encode_ordinary(&arguments.to_string()).len()
            }
            ContentItem::ToolResult { content, .. } => bpe.encode_ordinary(content).len(),
        }
    }

    total
}

fn find_safe_start(contents: &[ContentItem], mut start: usize) -> usize {
    loop {
        let call_ids = contents[start..]
            .iter()
            .flat_map(|item| match item {
                ContentItem::ToolCall(ToolCall { tool_call_id, .. }) => Some(tool_call_id.as_str()),
                _ => None,
            })
            .collect::<HashSet<_>>();

        let missing_call_ids = contents[start..]
            .iter()
            .flat_map(|item| match item {
                ContentItem::ToolResult { tool_call_id, .. }
                    if !call_ids.contains(tool_call_id.as_str()) =>
                {
                    Some(tool_call_id.as_str())
                }
                _ => None,
            })
            .collect::<HashSet<_>>();

        if missing_call_ids.is_empty() {
            break;
        }

        let Some(index) = contents[..start].iter().position(|item| matches!(item, ContentItem::ToolCall(ToolCall { tool_call_id, .. }) if missing_call_ids.contains(tool_call_id.as_str()))) else {
            break;
        };

        start = index;
    }

    start
}

pub mod compaction;
pub mod sliding_window;
pub mod summarization;
