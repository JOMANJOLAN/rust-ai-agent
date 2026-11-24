use ai_agent::{
    agent::Agent, llm_router::constant::DEEPSEEK_FLASH, tools::build_file_explorer_toolbox,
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

    let toolbox = Arc::new(build_file_explorer_toolbox(DEEPSEEK_FLASH));

    let instructions = concat!(
        "你是一位善于探索文件的助手。",
        "拿到一个压缩包时，先使用 unzip_file 解压，",
        "再用 list_files 看目录结构，靠文件名判断哪些文件可能相关，",
        "用 read_file 或 analyze_image 逐一确认，",
        "最后再给出结论，不要跳过探索步骤直接猜答案",
    );
    let user_input = concat!(
        "这个压缩包里，哪个候选人最符合职位要求？",
        r"压缩包路径：C:\Users\leisureman\Projects\Rust\candidates.zip",
    );

    let agent = Agent::new(DEEPSEEK_FLASH, Some(instructions), toolbox);
    let result = agent
        .run(Some(user_input), &Uuid::new_v4().to_string(), None)
        .await?;

    println!("Answer: {}", result.output.unwrap_or_default());
    println!(
        "steps: {}, events.len(): {}",
        result.context.current_step,
        result.context.events().len()
    );

    Ok(())
}
