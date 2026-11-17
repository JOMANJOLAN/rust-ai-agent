use crate::{llm_router::router::client_for, models::action_plan::ActionPlan};
use async_openai::types::chat::{
    ChatCompletionRequestSystemMessageArgs, ChatCompletionRequestUserMessageArgs,
    CreateChatCompletionRequestArgs, ResponseFormat,
};

pub async fn chat_completion_structured_json_object(
    model: &str,
    prompt: &str,
) -> anyhow::Result<ActionPlan> {
    let client = client_for(model)?;
    let messages = vec![
        ChatCompletionRequestSystemMessageArgs::default()
            .content(system_prompt())
            .build()?
            .into(),
        ChatCompletionRequestUserMessageArgs::default()
            .content(prompt)
            .build()?
            .into(),
    ];

    let format_setting = ResponseFormat::JsonObject;

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages(messages)
        .response_format(format_setting)
        .max_tokens(4096_u32)
        .build()?;

    let response = client.chat().create(request).await?;

    tracing::info!("Response: {:#?}", response);

    let plan = response
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .ok_or_else(|| anyhow::anyhow!("No content in response"))
        .and_then(|s| Ok(serde_json::from_str(&s)?))?;

    Ok(plan)
}

fn system_prompt() -> &'static str {
    use std::sync::OnceLock;

    static SYSTEM_PROMPT: OnceLock<String> = OnceLock::new();

    SYSTEM_PROMPT.get_or_init(|| {
        let schema = schemars::schema_for!(ActionPlan);
        let schema_str = serde_json::to_string_pretty(&schema).unwrap();

        format!(
            r#"
You are a planning assistant. Analyze the user's request and respond with a JSON object.

The output must be valid JSON that strictly confirms to this JSON schema:

{}

Rules:
- Output ONLY the raw JSON object, no markdown fences, no explanation
- All requires fields must be present
- `difficulty` must be exactly one of: "Easy", "Medium", "Hard"
- `steps` must be a non-empty array
- Respond with JSON only
"#,
            schema_str
        )
    })
}
