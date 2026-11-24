use ai_agent::{agent::Agent, llm_router::constant::DEEPSEEK_FLASH, tools::build_toolbox};
use std::sync::Arc;
use tracing::Level;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;
    tracing_subscriber::fmt().with_max_level(Level::INFO).init();

    let toolbox = Arc::new(build_toolbox().await?);
    let agent = Agent::new(DEEPSEEK_FLASH, Some("你是一个全能的助手"), toolbox);

    let result = agent
        .run(
            Some("我叫 Leisureman ，本科专业是计算机科学与技术。"),
            "turn1",
            None,
        )
        .await?;

    println!("Turn1 answer1: {}", result.output.unwrap_or_default());

    let result = agent
        .run(Some("我叫什么名字，我的本科专业是什么？"), "turn2", None)
        .await?;

    println!("Turn2 answer1: {}", result.output.unwrap_or_default());

    let result = agent
        .run(Some("我叫什么名字，我的本科专业是什么？"), "turn1", None)
        .await?;

    println!("Turn1 answer2: {}", result.output.unwrap_or_default());

    Ok(())
}
