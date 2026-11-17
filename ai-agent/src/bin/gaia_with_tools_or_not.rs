use ai_agent::{
    gaia::{
        dataset::load_gaia_level1,
        evaluator::{evaluate_gaia_single_json_object, evaluate_gaia_single_with_tools},
        models::GaiaEvalResult,
    },
    llm::semaphore::get_semaphore,
    llm_router::constant::DEEPSEEK_FLASH,
    tools::build_toolbox,
};
use std::{collections::HashMap, sync::Arc};
use tokio::task::JoinSet;
use tracing::Level;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    gaia_level1_experiment().await
}

async fn gaia_level1_experiment() -> anyhow::Result<()> {
    let problems = load_gaia_level1().await?;
    let toolbox = Arc::new(build_toolbox().await?);

    let mut set = JoinSet::new();

    for problem in problems.iter().cloned() {
        set.spawn(async move {
            let permit = get_semaphore().acquire().await?;
            let eval = evaluate_gaia_single_json_object(problem, DEEPSEEK_FLASH).await;
            drop(permit);
            Ok::<_, anyhow::Error>(("without_tools", eval))
        });
    }

    for problem in problems.iter().cloned() {
        let toolbox = Arc::clone(&toolbox);
        set.spawn(async move {
            let permit = get_semaphore().acquire().await?;
            let eval = evaluate_gaia_single_with_tools(problem, DEEPSEEK_FLASH, toolbox).await;
            drop(permit);
            Ok::<_, anyhow::Error>(("with_tools", eval))
        });
    }

    let mut results = HashMap::<String, Vec<GaiaEvalResult>>::new();
    while let Some(Ok(result)) = set.join_next().await {
        match result {
            Ok((group, eval)) => {
                tracing::info!("[{}] {:#?}", group, eval);
                results.entry(group.into()).or_default().push(eval);
            }
            Err(e) => tracing::error!("task panicked: {e}"),
        }
    }

    for group in ["with_tools", "without_tools"] {
        println!("=== {} ===", group);

        if let Some(evals) = results.get(group) {
            let correct = evals.iter().filter(|e| e.correct).count();
            let total = evals.len();
            tracing::info!(
                "{}: {}/{} ({:.1}%)",
                group,
                correct,
                total,
                correct as f64 / total as f64 * 100.0
            );
        }
    }

    Ok(())
}
