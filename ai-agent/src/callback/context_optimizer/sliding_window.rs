use std::collections::HashSet;

use crate::{
    agent::{
        ContentItem, ExecutionContext,
        llm_request::{BeforeLlmCallback, LlmRequest},
    },
    callback::context_optimizer::count_tokens,
};

pub struct SlidingWindow {
    pub model: String,
    pub token_threshold: usize,
    pub window_size: usize,
}

#[async_trait::async_trait]
impl BeforeLlmCallback for SlidingWindow {
    // 优化依然没有完成，但是先按下不表
    async fn call(&self, _context: &mut ExecutionContext, request: &mut LlmRequest) {
        // 防御性编程，防止少量 contents 触发滑动
        if request.contents.len() < self.window_size {
            return;
        }

        if count_tokens(&self.model, request) < self.token_threshold {
            return;
        }

        // 保留用户的提问
        let user_idx = request
            .contents
            .iter()
            .position(|item| matches!(item, ContentItem::Message { role, .. } if role == "user"));
        let Some(user_idx) = user_idx else { return };

        // let mut preserved = request.contents[..=user_idx].to_vec();

        // if remaining.len() > self.window_size {
        //     let cut = remaining.len() - self.window_size;
        //     remaining = remaining.split_off(cut);
        // }

        let start = find_safe_start(&request.contents, request.contents.len() - self.window_size);
        // 避免切割到保留区域
        let start = start.max(user_idx + 1);
        // let remaining = &request.contents[start..];

        // preserved.extend_from_slice(remaining);
        request.contents.drain(user_idx + 1..start);
    }
}

fn find_safe_start(contents: &[ContentItem], mut start: usize) -> usize {
    loop {
        let call_ids = contents[start..]
            .iter()
            .flat_map(|item| match item {
                ContentItem::ToolCall { tool_call_id, .. } => Some(tool_call_id.as_str()),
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

        let Some(index) = contents[..start].iter().position(|item| matches!(item, ContentItem::ToolCall { tool_call_id, .. } if missing_call_ids.contains(tool_call_id.as_str()))) else {
            break;
        };

        start = index;
    }

    start
}
