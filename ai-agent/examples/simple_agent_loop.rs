use ai_agent::{
    llm::complete::chat_completion, llm_router::constant::DEEPSEEK_FLASH, tools::build_toolbox,
};
use tracing::Level;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();

    tracing::subscriber::set_global_default(subscriber)?;

    let toolbox = build_toolbox().await?;

    let system_prompt = r#"
你是一个全能助手；
当你需要最新信息时，请使用搜索工具；
当你需要计算时，请使用计算器工具；
工具返回结果后，请直接使用这些结果回答，不要说不知道；
"#;

    let result = chat_completion(
        DEEPSEEK_FLASH,
        Some(system_prompt),
        "2026年世界杯决赛的比分是多少",
        &toolbox,
    )
    .await?;

    println!("answer 1: {}", result);

    let result = chat_completion(
        DEEPSEEK_FLASH,
        Some(system_prompt),
        "123456789 乘以 987654321 是多少？",
        &toolbox,
    )
    .await?;

    println!("answer 2: {}", result);

    Ok(())
}
