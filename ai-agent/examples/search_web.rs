use ai_agent::{
    knowledge_base::{
        chunk::fixed_length_chunking,
        search::{SearchHit, vector_search},
    },
    tools::web_search::execute::{SearchResult, WebSearchArgs, search_web},
};
use tiktoken_rs::cl100k_base;
use tracing::Level;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let query = "2026美加墨世界杯最佳射手";

    let web_search_args = WebSearchArgs {
        query: query.into(),
        max_results: 10,
        topic: "general".into(),
        time_range: Some("year".into()),
    };

    let output = search_web(web_search_args).await?;

    let full_text = output
        .results
        .iter()
        .map(|SearchResult { title, content, .. }| format!("Title: {}\n{}", title, content))
        .collect::<Vec<_>>()
        .join("\n\n");

    let enc = cl100k_base()?;

    let total_token = enc.encode_with_special_tokens(&full_text).len();

    println!("Total characters: {}", full_text.chars().count());
    println!("Total tokens: {}", total_token);

    let mut all_chunks = Vec::new();
    for SearchResult { title, content, .. } in &output.results {
        let text = format!("Title: {}\n{}", title, content);
        all_chunks.extend(fixed_length_chunking(&text, 500, 50)?);
    }

    println!("Total chunks: {}", all_chunks.len());

    let hits = vector_search(query, &all_chunks, 3).await?;

    println!();
    println!("Query: {}", query);
    println!("{}", "=".repeat(60));

    for (i, SearchHit { similarity, text }) in hits.iter().enumerate() {
        let preview = text.chars().take(300).collect::<String>();
        println!();
        println!("[{:02}] Similarity: {:.3}", i + 1, similarity);
        println!("{}", preview);
    }

    let selected_text = hits
        .iter()
        .map(|SearchHit { text, .. }| text.clone())
        .collect::<Vec<_>>()
        .join("\n\n");
    let selected_token = enc.encode_with_special_tokens(&selected_text).len();

    println!("{}", "=".repeat(60));
    println!("Total token: {}", total_token);
    println!("Selected token: {}", selected_token);
    println!(
        "Saving rate: {:.1}%",
        (1.0 - selected_token as f64 / total_token as f64) * 100.0
    );

    Ok(())
}
