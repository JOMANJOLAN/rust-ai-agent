use anyhow::Context;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, JsonSchema)]
pub struct WebSearchArgs {
    pub query: String,

    #[serde(default = "default_max_results")]
    #[schemars(range(min = 0, max = 20))]
    pub max_results: u8,

    #[serde(default = "default_topic")]
    pub topic: String,

    #[serde(default)]
    pub time_range: Option<String>,
}

pub fn default_max_results() -> u8 {
    2
}

pub fn default_topic() -> String {
    "general".into()
}

#[derive(Debug, Serialize)]
struct TavilyRequest<'a> {
    api_key: &'a str,
    query: &'a str,
    max_results: u8,
    topic: &'a str,

    #[serde(skip_serializing_if = "Option::is_none")]
    time_range: Option<&'a str>,

    search_depth: &'a str,
    include_answer: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub content: String,
    // pub score: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct TavilyResponse {
    results: Vec<SearchResult>,
    answer: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct WebSearchOutput {
    pub results: Vec<SearchResult>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
}

pub async fn search_web(args: WebSearchArgs) -> anyhow::Result<WebSearchOutput> {
    use std::env;

    let url = env::var("TAVILY_URL").context("TAVILY_URL not found")?;
    let api_key = env::var("TAVILY_API_KEY").context("TAVILY_API_KEY not found")?;

    let body = TavilyRequest {
        api_key: &api_key,
        query: &args.query,
        max_results: args.max_results,
        topic: &args.topic,
        time_range: args.time_range.as_deref(),
        search_depth: "advanced",
        include_answer: true,
    };

    let response = reqwest::Client::new()
        .post(url.as_str())
        .json(&body)
        .send()
        .await
        .context("request to Tavily failed")?;

    if !response.status().is_success() {
        anyhow::bail!("Tavily returned status: {}", response.status());
    }

    let parsed = response
        .json::<TavilyResponse>()
        .await
        .context("Failed to parse Tavily response")?;

    Ok(WebSearchOutput {
        results: parsed.results,
        answer: parsed.answer,
    })
}
