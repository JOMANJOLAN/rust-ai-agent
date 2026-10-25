use crate::tools::{
    calculator::execute::{CalculatorArgs, calculator},
    web_search::execute::{WebSearchArgs, search_web},
};
use async_openai::types::chat::{
    ChatCompletionMessageToolCall, ChatCompletionMessageToolCalls,
    ChatCompletionRequestAssistantMessageArgs, ChatCompletionRequestSystemMessageArgs,
    ChatCompletionRequestToolMessageArgs, ChatCompletionRequestUserMessageArgs,
    ChatCompletionTools, CreateChatCompletionRequestArgs, FunctionCall,
};

pub async fn chat_completion(
    model: &str,
    system: Option<&str>,
    prompt: &str,
    tools: Vec<ChatCompletionTools>,
) -> anyhow::Result<String> {
    let client = async_openai::Client::new();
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

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages(messages.clone())
        .tools(tools.clone())
        .max_tokens(4096_u32)
        .build()?;

    let response = client.chat().create(request).await?;

    tracing::info!("Response: {:#?}", response);

    let message = response
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("No choices in response"))?
        .message;

    if let Some(tool_calls) = message.tool_calls {
        messages.push(
            ChatCompletionRequestAssistantMessageArgs::default()
                .tool_calls(tool_calls.clone())
                .build()?
                .into(),
        );

        for tool_call in tool_calls {
            match tool_call {
                ChatCompletionMessageToolCalls::Function(ChatCompletionMessageToolCall {
                    id,
                    function: FunctionCall { name, arguments },
                }) => {
                    tracing::info!("Function: {}", name);
                    tracing::info!("Arguments: {}", arguments);

                    match name.as_str() {
                        "calculator" => {
                            let args = serde_json::from_str::<CalculatorArgs>(&arguments)?;
                            let result =
                                calculator(&args.operator, args.first_number, args.second_number);

                            let tool_result = match result {
                                Ok(calc_result) => calc_result.to_string(),
                                Err(err) => err,
                            };

                            tracing::info!("Calculator result: {}", tool_result);

                            messages.push(
                                ChatCompletionRequestToolMessageArgs::default()
                                    .tool_call_id(id.clone())
                                    .content(tool_result)
                                    .build()?
                                    .into(),
                            );
                        }
                        "web_search" => {
                            let args = serde_json::from_str::<WebSearchArgs>(&arguments)?;
                            let result = search_web(args).await;

                            let tool_result = match result {
                                Ok(output) => serde_json::to_string(&output)?,
                                Err(err) => err.to_string(),
                            };

                            tracing::info!("Web search result: {}", tool_result);

                            messages.push(
                                ChatCompletionRequestToolMessageArgs::default()
                                    .tool_call_id(id)
                                    .content(tool_result)
                                    .build()?
                                    .into(),
                            );
                        }
                        _ => {}
                    }
                }
                ChatCompletionMessageToolCalls::Custom(custom_call) => {
                    tracing::error!("Unsupported tool call type: {:#?}", custom_call)
                }
            }
        }

        let request = CreateChatCompletionRequestArgs::default()
            .model(model)
            .messages(messages.clone())
            .tools(tools.clone())
            .max_tokens(4096_u32)
            .build()?;

        let response = client.chat().create(request).await?;

        let content = response
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .ok_or_else(|| anyhow::anyhow!("No content in response"))?;

        return Ok(content);
    };

    let content = message
        .content
        .ok_or_else(|| anyhow::anyhow!("No content in response"))?;

    Ok(content)
}
