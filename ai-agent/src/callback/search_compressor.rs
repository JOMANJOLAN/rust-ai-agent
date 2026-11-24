use crate::{
    agent::{
        ContentItem, ExecutionContext, ToolResultStatus,
        callback::{AfterToolCallback, ToolResultView},
        event::ToolCall,
    },
    knowledge_base::{chunk::fixed_length_chunking, search::vector_search},
};
use serde_json::Value;

const THRESHOLD: usize = 2000;
const CHUNK_SIZE: usize = 500;
const OVERLAP: usize = 50;
const TOP_K: usize = 3;

pub struct SearchCompressorCallback;

#[async_trait::async_trait]
impl AfterToolCallback for SearchCompressorCallback {
    async fn call(
        &self,
        context: &ExecutionContext,
        tool_result: ToolResultView<'_>,
    ) -> Option<(ToolResultStatus, String)> {
        if tool_result.name != "web_search" || tool_result.status != ToolResultStatus::Success {
            return None;
        }
        if tool_result.content.len() < THRESHOLD {
            return None;
        }
        let query = extract_query(context, tool_result.tool_call_id)?;

        let chunks = fixed_length_chunking(tool_result.content, CHUNK_SIZE, OVERLAP).ok()?;
        if chunks.is_empty() {
            return None;
        }
        tracing::info!(
            "Compressing web_search result: {} chars -> chunking into {} pieces...",
            tool_result.content.chars().count(),
            chunks.len()
        );

        match vector_search(&query, &chunks, TOP_K).await {
            Ok(hits) => {
                let compressed = hits
                    .iter()
                    .map(|hit| format!("{}\n\n", hit.text))
                    .collect::<String>();
                tracing::info!(
                    "Compress completed: {} chars to {} chars (top {} of {} chunks)",
                    tool_result.content.chars().count(),
                    compressed.chars().count(),
                    TOP_K,
                    chunks.len()
                );
                Some((ToolResultStatus::Success, compressed))
            }
            Err(err) => {
                tracing::warn!("Search compression skipped: {}", err);
                None
            }
        }
    }
}

fn extract_query<'a>(context: &'a ExecutionContext, tool_call_id: &'a str) -> Option<&'a str> {
    context
        .events()
        .iter()
        .flat_map(|event| &event.content)
        .find_map(|item| match item {
            ContentItem::ToolCall(ToolCall {
                tool_call_id: id,
                name,
                arguments,
            }) if tool_call_id == id && name == "web_search" => {
                arguments.get("query").and_then(Value::as_str)
            }
            _ => None,
        })
}
