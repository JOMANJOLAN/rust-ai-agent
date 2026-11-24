use ai_agent::{
    agent::{Agent, llm_request::BeforeLlmCallback},
    callback::context_optimizer::{ContextOptimizer, sliding_window::SlidingWindow},
    llm_router::constant::DEEPSEEK_FLASH,
    tools::{ToolBox, build_toolbox},
};
use std::sync::Arc;
use tracing::Level;
use uuid::Uuid;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;
    tracing_subscriber::fmt().with_max_level(Level::INFO).init();

    let toolbox = Arc::new(build_toolbox().await?);

    {
        let sliding_window = SlidingWindow {
            model: DEEPSEEK_FLASH.into(),
            token_threshold: 3_500,
            window_size: 2,
        };
        run_demo(
            "Demo 1: SlidingWindow",
            toolbox.clone(),
            Arc::new(sliding_window),
        )
        .await?;
    }

    {
        let context_optimizer = ContextOptimizer {
            token_threshold: 3_500,
            compation_keep_recent: 2,
            enable_summarization: false,
            ..ContextOptimizer::new(DEEPSEEK_FLASH)
        };
        run_demo(
            "Demo 2: Compaction",
            toolbox.clone(),
            Arc::new(context_optimizer),
        )
        .await?;
    }

    {
        let context_optimizer = ContextOptimizer {
            token_threshold: 3_500,
            summarization_keep_recent: 4,
            enable_compaction: false,
            ..ContextOptimizer::new(DEEPSEEK_FLASH)
        };
        run_demo(
            "Demo 3: Summarization",
            toolbox.clone(),
            Arc::new(context_optimizer),
        )
        .await?;
    }

    {
        let context_optimizer = ContextOptimizer {
            token_threshold: 3_500,
            compation_keep_recent: 2,
            summarization_keep_recent: 4,
            ..ContextOptimizer::new(DEEPSEEK_FLASH)
        };
        run_demo(
            "Demo 4: Compaction & Summarization",
            toolbox.clone(),
            Arc::new(context_optimizer),
        )
        .await?;
    }

    Ok(())
}

// 出现了 compact 之前和之后的 token 数差不多的情况，可能是一次性发起多个搜索导致的。
// 这说明目前的逻辑对工具并行调用的场景的效果有限
// const SYSTEM_PROMPT: &str = "你是一个善用网页搜索的研究助手。请在 5 轮以内（含 5 轮），用不同角度的关键字逐步深入搜索，最后再给出总结。";

const SYSTEM_PROMPT: &str = "你是一个善用网页搜索的研究助手。
请每次只调用一次 web_search，拿到结果并看完之后再决定下一步搜什么，不要一次性并行发起多个搜索。
请在 6 轮以内（含 6 轮），每轮换一个不同角度或关键词，最后再给出总结。";
const QUERY: &str = "帮我搜索一下 2026 世界人工智能大会 WAIC 的三个亮点，并各自搜索一次细节。";

async fn run_demo(
    title: &str,
    toolbox: Arc<ToolBox>,
    callback: Arc<dyn BeforeLlmCallback>,
) -> anyhow::Result<()> {
    println!();
    println!("======== {} ========", title);

    let agent = Agent::new(DEEPSEEK_FLASH, Some(SYSTEM_PROMPT), toolbox)
        .with_max_steps(10)
        .with_before_llm_callback(callback);
    let result = agent
        .run(Some(QUERY), &Uuid::new_v4().to_string(), None)
        .await?;

    println!("Final answer: {}", result.output.unwrap_or_default());
    println!("Total token usage: {}", result.context.usage.total_tokens);

    Ok(())
}
