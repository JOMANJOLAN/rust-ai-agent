use crate::agent::{ContentItem, event::ToolCall, llm_request::LlmRequest};
use serde_json::Value;
use std::collections::HashMap;

pub struct Compaction {
    pub keep_recent: usize,
}

impl Compaction {
    pub fn apply(&self, request: &mut LlmRequest) {
        let protect_from = request.contents.len().saturating_sub(self.keep_recent);
        let mut call_args = HashMap::new();

        for (i, item) in request.contents.iter_mut().enumerate() {
            match item {
                ContentItem::ToolCall(ToolCall {
                    tool_call_id,
                    arguments,
                    ..
                }) => {
                    call_args.insert(tool_call_id.clone(), arguments.clone());
                }
                ContentItem::ToolResult {
                    tool_call_id,
                    name,
                    content,
                    ..
                } => {
                    if i >= protect_from {
                        continue;
                    }

                    let args = call_args.get(tool_call_id);
                    match name.as_str() {
                        "read_file" => {
                            let file_path = args
                                .and_then(|value| value.get("file_path"))
                                .and_then(Value::as_str)
                                .unwrap_or("unknown");

                            *content = format!(
                                "File '{}' was already read. Call read_file again if you need it.",
                                file_path
                            )
                        }
                        "web_search" => {
                            let query = args
                                .and_then(|value| value.get("query"))
                                .and_then(Value::as_str)
                                .unwrap_or("unknown");

                            *content = format!(
                                "Search results for '{}' were already processed. Call web_search again if you need them.",
                                query
                            );
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
}
