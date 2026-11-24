use ai_agent::{
    agent::Agent, callback::search_compressor::SearchCompressorCallback,
    llm_router::constant::DEEPSEEK_FLASH, tools::build_toolbox,
};
use std::sync::Arc;
use tracing::Level;
use tracing_subscriber::FmtSubscriber;
use uuid::Uuid;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let toolbox = Arc::new(build_toolbox().await?);

    let instructions = "你是一位善于网页搜索的助手。";
    let query = "2026 世界人工智能大会 WAIC 有什么亮点？";

    let agent = Agent::new(DEEPSEEK_FLASH, Some(instructions), toolbox)
        .with_max_steps(5)
        .with_after_tool_callback(Arc::new(SearchCompressorCallback));

    let result = agent
        .run(Some(query), &Uuid::new_v4().to_string(), None)
        .await?;
    println!("Final answer: {}", result.output.unwrap_or_default());

    Ok(())
}
