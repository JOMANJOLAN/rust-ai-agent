use ai_agent::{
    llm::{semaphore::get_semaphore, stream::chat_completion_stream_with_retry},
    llm_router::constant::KIMI_K2_7_CODE_HIGHSPEED,
};
use std::env;
use tokio::task::JoinSet;
use tracing::{Instrument, Level};
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();

    tracing::subscriber::set_global_default(subscriber)?;

    let url = env::var("OPENAI_BASE_URL")?;
    let api_key = env::var("OPENAI_API_KEY")?;

    tracing::info!("OPENAI_BASE_URL={}", url);
    tracing::info!("OPENAI_API_KEY={}", api_key);

    let prompts = &[
        "帮我规划：学会用 Rust 写一个 CLI 工具",
        "规划一次从北京到上海的 3 天商务出差，包含交通、住宿、会议安排",
        "真空光速下贴地表绕赤道一圈需要多久，精确到5位数字",
        // "规划一个从零搭建到上线生产环境的微服务系统迁移方案，覆盖 20 个以上具体步骤，每步包含依赖关系、验收标准、风险点",
        // "把大象装进冰箱",
        // "规划如何用现有物理定律实现永动机",
        // "Plan a 2-week solo backpacking trip across Japan with a $2000 budget",
        // "规划把一个单体 Python 服务拆成 3 个微服务：1) 用户服务 2) 订单服务 3) 支付服务。要求步骤之间有明确的前置依赖，能并行的地方要标注可并行",
        // "请用 ```json 代码块包裹你的答案，规划一次周末露营",
        // "规划：用 \"Rust\" 处理含 emoji 😀 和换行\\n的用户评论，输出到 CSV",
    ];

    let mut set = JoinSet::new();
    for prompt in prompts {
        let span = tracing::info_span!("Chat", prompt = prompt);
        set.spawn(
            async move {
                tracing::info!("\n\n{}", prompt);
                let permit = get_semaphore().acquire().await?;
                let output = chat_completion_stream_with_retry(
                    KIMI_K2_7_CODE_HIGHSPEED,
                    Some("你是一个全能的助手"),
                    prompt,
                )
                .await?;
                drop(permit);
                Ok::<_, anyhow::Error>((prompt, output))
            }
            .instrument(span),
        );
    }

    while let Some(result) = set.join_next().await {
        match result {
            Ok(Ok((prompt, output))) => tracing::info!("\n{}\n{}", prompt, output),
            Ok(Err(err)) => tracing::error!("{}", err),
            Err(err) => tracing::error!("{}", err),
        }
    }

    Ok(())
}
