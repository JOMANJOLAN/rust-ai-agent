use crate::{llm_router::router::client_for, models::action_plan::ActionPlan};
use async_openai::types::chat::{
    ChatCompletionRequestSystemMessageArgs, ChatCompletionRequestUserMessageArgs,
    CreateChatCompletionRequestArgs, ResponseFormat, ResponseFormatJsonSchema,
};
use async_stream::stream;
use backon::{ExponentialBuilder, Retryable};
use futures::{Stream, StreamExt};

fn chat_complete_stream(
    model: &str,
    system: Option<&str>,
    prompt: &str,
) -> impl Stream<Item = anyhow::Result<String>> {
    stream! {
        let client = client_for(model)?;
        let mut messages = vec![];

        if let Some(system) = system {
            messages.push(
                ChatCompletionRequestSystemMessageArgs::default()
                    .content(system)
                    .build()?
                    .into(),
            );
        }

        messages.push(
            ChatCompletionRequestUserMessageArgs::default()
                .content(prompt)
                .build()?
                .into(),
        );

        let schema = schemars::schema_for!(ActionPlan);
        let schema_json = schema.as_value().clone();
        let format_setting = ResponseFormat::JsonSchema {
            json_schema: ResponseFormatJsonSchema {
                description: Some(
                    "A step-by-step agent action plan with difficulty and time estimated".into(),
                ),
                name: "action_plan".into(),
                schema: schema_json,
                strict: Some(true),
            },
        };

        let request = CreateChatCompletionRequestArgs::default()
            .model(model)
            .messages(messages)
            .response_format(format_setting)
            .max_tokens(4096_u32)
            .build()?;

        let mut stream = client.chat().create_stream(request).await?;

        while let Some(response_result) = stream.next().await {
            match response_result {
                Ok(chunk) => {
                    if let Some(choice) = chunk.choices.first()
                    && let Some(new_text) = &choice.delta.content {
                        yield Ok(new_text.clone())
                    }
                }
                Err(err) => yield Err(err.into()),
            }
        }
    }
}

pub async fn chat_completion_stream_with_retry(
    model: &str,
    system: Option<&str>,
    prompt: &str,
) -> anyhow::Result<String> {
    let op = || async {
        let stream = chat_complete_stream(model, system, prompt);

        futures::pin_mut!(stream);
        let mut output = String::new();
        while let Some(result) = stream.next().await {
            match result {
                Ok(text) => {
                    output.push_str(&text);
                    print!("{}", text);
                }
                Err(err) => {
                    tracing::error!("\nError while streaming: {}", err);
                    return Err(err);
                }
            }
        }

        Ok(output)
    };

    op.retry(ExponentialBuilder::default().with_max_times(3))
        .await
}
