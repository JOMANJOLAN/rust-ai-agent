use crate::agent::{ContentItem, llm_request::LlmRequest};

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
            ContentItem::ToolCall {
                name, arguments, ..
            } => {
                bpe.encode_ordinary(name).len() + bpe.encode_ordinary(&arguments.to_string()).len()
            }
            ContentItem::ToolResult { content, .. } => bpe.encode_ordinary(content).len(),
        }
    }

    total
}

pub mod compaction;
pub mod sliding_window;
