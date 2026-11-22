use crate::{
    agent::{
        ContentItem, ExecutionContext,
        llm_request::{BeforeLlmCallback, LlmRequest},
    },
    callback::context_optimizer::{count_tokens, find_safe_start},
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
        let before = count_tokens(&self.model, request);

        // 防御性编程，防止少量 contents 触发滑动
        if request.contents.len() < self.window_size {
            return;
        }

        if before < self.token_threshold {
            return;
        }

        tracing::info!(
            "SlidingWindow: {} tokens >= threshold {}, trimming to last {} items...",
            before,
            self.token_threshold,
            self.window_size
        );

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

        let after = count_tokens(&self.model, request);
        tracing::info!(
            "SlidingWindow: after trim, {} tokens ({} items kept).",
            after,
            request.contents.len()
        );
    }
}
