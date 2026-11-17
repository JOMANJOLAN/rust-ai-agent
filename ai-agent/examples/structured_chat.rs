use ai_agent::{llm, llm_router::constant::KIMI_K2_7_CODE_HIGHSPEED};
use tracing::Level;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let url = std::env::var("OPENAI_BASE_URL")?;
    println!("OPENAI_BASE_URL={}", url);
    let api_key = std::env::var("OPENAI_API_KEY")?;
    println!("OPENAI_API_KEY={}", api_key);

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let prompt = "真空光速下贴地表绕赤道一圈需要多久，精确到5位数字";
    let plan = llm::structured::chat_completion_structured(
        KIMI_K2_7_CODE_HIGHSPEED,
        Some("你是一个严谨的数学家"),
        prompt,
    )
    .await?;

    println!("\"{}\": {:#?}", prompt, plan);

    Ok(())
}
