use crate::{
    agent::Agent, gaia::models::GaiaOutput, llm_router::router::client_for, tools::ToolBox,
};
use async_openai::types::chat::{
    ChatCompletionRequestSystemMessageArgs, ChatCompletionRequestUserMessageArgs,
    CreateChatCompletionRequest, CreateChatCompletionRequestArgs, FinishReason, ResponseFormat,
    ResponseFormatJsonSchema,
};
use backon::{BackoffBuilder, Retryable};
use std::sync::Arc;
use uuid::Uuid;

pub const GAIA_PROMPT: &'static str = r#"
You are a general AI assistant. I will ask you a question.
First, determine if you can solve this problem with your current capabilities and set "is_solvable" accordingly.
If you can solve it, set "is_solvable" to true and provide your answer in "final_answer".
If you cannot solve it, set "is_solvable" to false and explain why in "unsolvable_reason".
Your final answer should be a number OR as few words as possible OR a comma-separated list of numbers and/or strings.
If you are asked for a number, don't use a comma to write your number neither use units such as $ or percent sign unless specified otherwise.
If you are asked for a string, don't use articles, neither abbreviations (e.g., for cities), and write the digits in plain text unless specified otherwise.
If you are asked for a comma-separated list, apply the above rules depending on whether the element is a number or a string.
"#;

/// 把 GaiaOutput 的 JSON Schema 与规则拼成 system prompt<br/>
/// OnceLock 只算一次
fn gaia_output_schema_prompt() -> &'static str {
    use std::sync::OnceLock;

    static PROMPT: OnceLock<String> = OnceLock::new();

    PROMPT.get_or_init(|| {
        let schema = schemars::schema_for!(GaiaOutput);
        let schema_str = serde_json::to_string_pretty(&schema).unwrap();

        format!(
            r#"
You are a problem-solving assistant. Analyze the user's request and respond with a JSON object.

The output must be valid JSON that strictly conforms to this JSON schema:

{}

Rules:
- Output ONLY the raw JSON object, no markdown fences, no explanation
- All required fields must be present
- `is_solvable`: whether the problem can be solved
- `unsolvable_reason`: reason when not solvable, otherwise an empty string
- `final_answer`: the final answer when solvable, otherwise an empty string
- Respond with JSON only
"#,
            schema_str
        )
    })
}

fn build_request(
    model: &str,
    system: &str,
    prompt: &str,
) -> anyhow::Result<CreateChatCompletionRequest> {
    let schema = schemars::schema_for!(GaiaOutput);
    let schema_json = serde_json::to_value(schema)?;
    let format_setting = ResponseFormat::JsonSchema {
        json_schema: ResponseFormatJsonSchema {
            description: Some("GAIA problem solving output".into()),
            name: "gaia_output".into(),
            schema: schema_json,
            strict: Some(true),
        },
    };

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages([
            ChatCompletionRequestSystemMessageArgs::default()
                .content(system)
                .build()?
                .into(),
            ChatCompletionRequestUserMessageArgs::default()
                .content(prompt)
                .build()?
                .into(),
        ])
        .response_format(format_setting)
        .build()?;

    Ok(request)
}

fn build_request_json_object(
    model: &str,
    system: &str,
    prompt: &str,
) -> anyhow::Result<CreateChatCompletionRequest> {
    let system_content = format!("{}\n\n{}", system, gaia_output_schema_prompt());

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages([
            ChatCompletionRequestSystemMessageArgs::default()
                .content(system_content)
                .build()?
                .into(),
            ChatCompletionRequestUserMessageArgs::default()
                .content(prompt)
                .build()?
                .into(),
        ])
        .response_format(ResponseFormat::JsonObject)
        .build()?;

    Ok(request)
}

async fn solve_request(request: CreateChatCompletionRequest) -> anyhow::Result<GaiaOutput> {
    let client = client_for(&request.model)?;

    let response = client.chat().create(request).await?;

    let choice = response
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("No choices in response"))?;

    if choice.finish_reason == Some(FinishReason::ContentFilter) {
        return Ok(GaiaOutput {
            is_solvable: false,
            unsolvable_reason: format!("Model refuse to answer"),
            final_answer: String::new(),
        });
    }

    let content = choice
        .message
        .content
        .ok_or_else(|| anyhow::anyhow!("No content in response"))?;

    let output = serde_json::from_str::<GaiaOutput>(&content)?;

    Ok(output)
}

async fn solve_problem(model: &str, system: &str, prompt: &str) -> anyhow::Result<GaiaOutput> {
    solve_request(build_request(model, system, prompt)?).await
}

async fn solve_problem_json_object(
    model: &str,
    system: &str,
    prompt: &str,
) -> anyhow::Result<GaiaOutput> {
    solve_request(build_request_json_object(model, system, prompt)?).await
}

pub async fn solve_problem_with_retry(
    model: &str,
    system: &str,
    prompt: &str,
) -> anyhow::Result<GaiaOutput> {
    let op = || async { solve_problem(model, system, prompt).await };

    op.retry(backon::ExponentialBuilder::new().with_max_times(3).build())
        .await
}

pub async fn solve_problem_json_object_with_retry(
    model: &str,
    system: &str,
    prompt: &str,
) -> anyhow::Result<GaiaOutput> {
    let op = || async { solve_problem_json_object(model, system, prompt).await };

    op.retry(backon::ExponentialBuilder::new().with_max_times(3).build())
        .await
}

pub async fn solve_problem_with_tools(
    model: &str,
    system: &str,
    prompt: &str,
    toolbox: Arc<ToolBox>,
) -> anyhow::Result<GaiaOutput> {
    let agent = Agent::new(model, Some(system), toolbox);
    let result = agent
        .run_structured(Some(prompt), &Uuid::new_v4().to_string(), None)
        .await?;
    match result.output {
        Some(output) => Ok(output),
        None => Err(anyhow::anyhow!(
            "Unexpected pending tool calls: {:#?}.",
            result.pending_tool_calls
        )),
    }
}
