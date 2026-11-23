use crate::{
    agent::ExecutionContext, llm_router::router::client_for, session::model::Session,
    tools::ToolBox,
};
use async_openai::types::chat::{
    ChatCompletionMessageToolCall, ChatCompletionMessageToolCalls,
    ChatCompletionRequestAssistantMessageArgs, ChatCompletionRequestSystemMessageArgs,
    ChatCompletionRequestToolMessageArgs, ChatCompletionRequestUserMessageArgs,
    CreateChatCompletionRequestArgs, FunctionCall,
};

pub async fn chat_completion(
    model: &str,
    system: Option<&str>,
    prompt: &str,
    toolbox: &ToolBox,
) -> anyhow::Result<String> {
    let client = client_for(model)?;
    let mut messages = vec![];

    let context = ExecutionContext::new(Session::new(String::new(), None));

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

    let tool_definitions = toolbox
        .values()
        .filter_map(|tool| match tool.definition() {
            Ok(def) => Some(def),
            Err(err) => {
                tracing::warn!(
                    "Skip tool {}, failed to get definition: {}",
                    tool.name(),
                    err
                );
                None
            }
        })
        .collect::<Vec<_>>();

    loop {
        let request = CreateChatCompletionRequestArgs::default()
            .model(model)
            .messages(messages.clone())
            .tools(tool_definitions.clone())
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
                        tracing::info!("Tool call: {}({})", name, arguments);

                        let tool_result = match toolbox.get(&name) {
                            Some(tool) => match tool.execute(&arguments, &context).await {
                                Ok(result) => {
                                    tracing::info!("Tool result: {}", result);
                                    result
                                }
                                Err(err) => {
                                    let msg = format!("Tool execution error: {}", err);
                                    tracing::error!("{}", msg);
                                    msg
                                }
                            },
                            None => {
                                let msg = format!("Tool execution error: tool({}) not found", name);
                                tracing::error!("{}", msg);
                                msg
                            }
                        };

                        messages.push(
                            ChatCompletionRequestToolMessageArgs::default()
                                .tool_call_id(id)
                                .content(tool_result)
                                .build()?
                                .into(),
                        );
                    }
                    ChatCompletionMessageToolCalls::Custom(custom_call) => {
                        tracing::error!("Unsupported tool call type: {:#?}", custom_call)
                    }
                }
            }
        } else {
            let content = message
                .content
                .ok_or_else(|| anyhow::anyhow!("No content in final response"))?;

            return Ok(content);
        }
    }
}
