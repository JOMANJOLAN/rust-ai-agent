use crate::{
    agent::{
        ContentItem, Event, ExecutionContext, ToolResultStatus,
        callback::{AfterToolCallback, BeforeToolCallback, ToolCallView, ToolResultView},
        confirmation::{PendingToolCall, ToolConfirmation},
        context::TokenUsage,
        event::ToolCall,
        llm_request::{BeforeLlmCallback, LlmRequest},
    },
    llm_router::router::{client_for, config_for},
    session::manager::{InMemorySessionManager, SessoinManager},
    tools::ToolBox,
};
use async_openai::types::chat::{
    ChatCompletionMessageToolCall, ChatCompletionMessageToolCalls,
    ChatCompletionRequestAssistantMessageArgs, ChatCompletionRequestMessage,
    ChatCompletionRequestSystemMessageArgs, ChatCompletionRequestToolMessageArgs,
    ChatCompletionRequestUserMessageArgs, ChatCompletionTool, ChatCompletionToolChoiceOption,
    ChatCompletionTools, CreateChatCompletionRequest, CreateChatCompletionRequestArgs,
    CreateChatCompletionResponse, FunctionCall, FunctionObjectArgs, ToolChoiceOptions,
};
use backon::{ExponentialBuilder, Retryable};
use schemars::JsonSchema;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};

#[derive(Debug, Serialize)]
struct CreateChatCompletionRequestByot {
    #[serde(flatten)]
    request: CreateChatCompletionRequest,

    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    yot: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentStatus {
    Completed,
    PendingConfirmation,
}

/// 一次 Agent 执行的结果：最终答案 + 完整的执行轨迹<br/>
/// 方便事后调试，查看每一步到底发生了什么
#[derive(Debug)]
pub struct AgentResult {
    pub output: Option<String>,
    pub context: ExecutionContext,

    pub status: AgentStatus,
    pub pending_tool_calls: Vec<PendingToolCall>,
}

#[derive(Debug)]
pub struct StructuredAgentResult<T> {
    pub output: Option<T>,
    pub context: ExecutionContext,

    pub status: AgentStatus,
    pub pending_tool_calls: Vec<PendingToolCall>,
}

pub struct Agent {
    model: String,
    instructions: Option<String>,
    toolbox: Arc<ToolBox>,
    max_steps: u32,

    before_tool_callbacks: Vec<Arc<dyn BeforeToolCallback>>,
    after_tool_callbacks: Vec<Arc<dyn AfterToolCallback>>,

    before_llm_callbacks: Vec<Arc<dyn BeforeLlmCallback>>,

    session_manager: Box<dyn SessoinManager>,
}

impl Agent {
    pub fn new(
        model: impl Into<String>,
        instructions: Option<impl Into<String>>,
        toolbox: Arc<ToolBox>,
    ) -> Self {
        Self {
            model: model.into(),
            instructions: instructions.map(Into::into),
            toolbox,
            max_steps: 10,

            before_tool_callbacks: Vec::new(),
            after_tool_callbacks: Vec::new(),

            before_llm_callbacks: Vec::new(),

            session_manager: Box::new(InMemorySessionManager::new()),
        }
    }

    /// 覆盖默认的步数上限（默认10），避免 agent 陷入死循环
    pub fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_before_tool_callback(mut self, callback: Arc<dyn BeforeToolCallback>) -> Self {
        self.before_tool_callbacks.push(callback);
        self
    }

    pub fn with_after_tool_callback(mut self, callback: Arc<dyn AfterToolCallback>) -> Self {
        self.after_tool_callbacks.push(callback);
        self
    }

    pub fn with_before_llm_callback(mut self, callback: Arc<dyn BeforeLlmCallback>) -> Self {
        self.before_llm_callbacks.push(callback);
        self
    }

    pub fn with_session_manager(mut self, session_manager: impl SessoinManager + 'static) -> Self {
        self.session_manager = Box::new(session_manager);
        self
    }

    async fn run_core(
        &self,
        user_input: Option<&str>,
        session_id: &str,
        tool_confirmations: Option<Vec<ToolConfirmation>>,
    ) -> anyhow::Result<AgentResult> {
        let session = self.session_manager.get_or_create(session_id, None).await?;
        let mut context = ExecutionContext::new(session);

        if let Some(user_input) = user_input {
            context.add_event(Event::new(
                context.execution_id.clone(),
                "user",
                vec![ContentItem::Message {
                    role: "user".into(),
                    content: user_input.into(),
                }],
            ));
        }

        if let Some(tool_confirmations) = tool_confirmations {
            let value = serde_json::to_value(tool_confirmations)?;
            context
                .state_mut()
                .insert("tool_confirmations".into(), value);
        }

        let client = client_for(&self.model)?;

        let tool_definitions = self
            .toolbox
            .values()
            .flat_map(|tool| match tool.definition() {
                Ok(definition) => Some(definition),
                Err(e) => {
                    tracing::warn!(
                        "Skip tool {}, failed to get its definition: {}",
                        tool.name(),
                        e
                    );
                    None
                }
            })
            .collect::<Vec<_>>();

        loop {
            if context.current_step >= self.max_steps {
                anyhow::bail!(
                    "Agent exceeded the maximum of {} steps without a final answer",
                    self.max_steps
                );
            }

            let llm_request = self.prepare_llm_request(&mut context).await?;
            let messages = self.build_messages(&llm_request)?;

            let request = CreateChatCompletionRequestArgs::default()
                .model(self.model.clone())
                .messages(messages)
                .tools(tool_definitions.clone())
                .max_tokens(4096_u32)
                .build()?;

            let yot = config_for(&self.model)?
                .extra_body
                .as_ref()
                .and_then(|body| body.get("Agent::run"));

            let client_chat_create = || async {
                client
                    .chat()
                    .create_byot::<_, CreateChatCompletionResponse>(
                        CreateChatCompletionRequestByot {
                            request: request.clone(),
                            yot: yot.cloned(),
                        },
                    )
                    .await
            };

            let response = client_chat_create
                .retry(ExponentialBuilder::default().with_max_times(3))
                .await?;

            if let Some(usage) = response.usage {
                context.usage += TokenUsage::from(usage);
            }

            let message = response
                .choices
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("No choices in response"))?
                .message;

            if let Some(tool_calls) = message.tool_calls {
                self.record_tool_calls(&mut context, &tool_calls);
                self.execute_tool_calls(&mut context, &tool_calls).await;

                if let Some(raw_pending) = context.state_mut().get("pending_tool_calls").cloned() {
                    let pending_tool_calls = serde_json::from_value(raw_pending)?;
                    self.session_manager.save(context.session.clone()).await?;
                    return Ok(AgentResult {
                        output: None,
                        context,
                        status: AgentStatus::PendingConfirmation,
                        pending_tool_calls,
                    });
                }
            } else {
                let content = message
                    .content
                    .ok_or_else(|| anyhow::anyhow!("No content in final response"))?;

                context.add_event(Event::new(
                    context.execution_id.as_str(),
                    "agent",
                    vec![ContentItem::Message {
                        role: "assistant".into(),
                        content: content.clone(),
                    }],
                ));
                context.final_result = Some(content.clone());

                self.session_manager.save(context.session.clone()).await?;

                return Ok(AgentResult {
                    output: Some(content),
                    context,
                    status: AgentStatus::Completed,
                    pending_tool_calls: Vec::new(),
                });
            }

            context.increment_step();
        }
    }

    pub async fn run(
        &self,
        user_input: Option<&str>,
        session_id: &str,
        tool_confirmations: Option<Vec<ToolConfirmation>>,
    ) -> anyhow::Result<AgentResult> {
        match self
            .run_core(user_input, session_id, tool_confirmations)
            .await
        {
            Ok(result) => {
                self.session_manager
                    .save(result.context.session.clone())
                    .await?;
                Ok(result)
            }
            Err(err) => Err(err),
        }
    }

    async fn run_structured_core<T>(
        &self,
        user_input: Option<&str>,
        session_id: &str,
        tool_confirmations: Option<Vec<ToolConfirmation>>,
    ) -> anyhow::Result<StructuredAgentResult<T>>
    where
        T: JsonSchema + DeserializeOwned,
    {
        let session = self.session_manager.get_or_create(session_id, None).await?;
        let mut context = ExecutionContext::new(session);

        if let Some(user_input) = user_input {
            context.add_event(Event::new(
                context.execution_id.clone(),
                "user",
                vec![ContentItem::Message {
                    role: "user".into(),
                    content: user_input.into(),
                }],
            ));
        }

        if let Some(tool_confirmations) = tool_confirmations {
            let value = serde_json::to_value(tool_confirmations)?;
            context
                .state_mut()
                .insert("tool_confirmations".into(), value);
        }

        let client = client_for(&self.model)?;

        let mut tool_definitions = self
            .toolbox
            .values()
            .flat_map(|tool| match tool.definition() {
                Ok(definition) => Some(definition),
                Err(e) => {
                    tracing::warn!(
                        "Skip tool {}, failed to get its definition: {}",
                        tool.name(),
                        e
                    );
                    None
                }
            })
            .collect::<Vec<_>>();
        tool_definitions.push(final_answer_tool_definition::<T>()?);

        loop {
            if context.current_step >= self.max_steps {
                anyhow::bail!(
                    "Agent exceeded the maximum of {} steps without a final answer",
                    self.max_steps
                );
            }

            let llm_request = self.prepare_llm_request(&mut context).await?;
            let messages = self.build_messages(&llm_request)?;

            let request = CreateChatCompletionRequestArgs::default()
                .model(self.model.clone())
                .messages(messages)
                .tools(tool_definitions.clone())
                .tool_choice(ChatCompletionToolChoiceOption::Mode(
                    ToolChoiceOptions::Required,
                ))
                .max_tokens(4096_u32)
                .build()?;

            let yot = config_for(&self.model)?
                .extra_body
                .as_ref()
                .and_then(|body| body.get("Agent::run_structured"));

            let client_chat_create = || async {
                client
                    .chat()
                    .create_byot::<_, CreateChatCompletionResponse>(
                        CreateChatCompletionRequestByot {
                            request: request.clone(),
                            yot: yot.cloned(),
                        },
                    )
                    .await
            };

            let response = client_chat_create
                .retry(ExponentialBuilder::default().with_max_times(3))
                .await?;

            if let Some(usage) = response.usage {
                context.usage += TokenUsage::from(usage);
            }

            let message = response
                .choices
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("No choices in response"))?
                .message;

            let tool_calls = message.tool_calls.ok_or_else(|| {
                anyhow::anyhow!("Model returned no tool calls despite tool_choice = required")
            })?;

            self.record_tool_calls(&mut context, &tool_calls);

            let final_call = tool_calls.iter().find_map(|tool_call| match tool_call {
                ChatCompletionMessageToolCalls::Function(tool_call)
                    if tool_call.function.name == "final_answer" =>
                {
                    Some(tool_call)
                }
                _ => None,
            });

            if let Some(ChatCompletionMessageToolCall {
                id: tool_call_id,
                function: FunctionCall { name: _, arguments },
            }) = final_call
            {
                let raw_arguments = arguments;
                let parsed = serde_json::from_str::<T>(&raw_arguments)?;

                context.add_event(Event::new(
                    context.execution_id.as_str(),
                    "tool",
                    vec![ContentItem::ToolResult {
                        tool_call_id: tool_call_id.clone(),
                        name: "final_answer".into(),
                        status: ToolResultStatus::Success,
                        content: arguments.clone(),
                    }],
                ));
                context.final_result = Some(arguments.clone());

                return Ok(StructuredAgentResult {
                    output: Some(parsed),
                    context,

                    status: AgentStatus::Completed,
                    pending_tool_calls: Vec::new(),
                });
            }

            self.execute_tool_calls(&mut context, &tool_calls).await;

            if let Some(raw_pending) = context.state_mut().get("pending_tool_calls").cloned() {
                let pending_tool_calls = serde_json::from_value(raw_pending)?;
                self.session_manager.save(context.session.clone()).await?;

                return Ok(StructuredAgentResult {
                    output: None,
                    context,
                    status: AgentStatus::PendingConfirmation,
                    pending_tool_calls,
                });
            }

            context.increment_step();
        }
    }

    pub async fn run_structured<T>(
        &self,
        user_input: Option<&str>,
        session_id: &str,
        tool_confirmations: Option<Vec<ToolConfirmation>>,
    ) -> anyhow::Result<StructuredAgentResult<T>>
    where
        T: JsonSchema + DeserializeOwned,
    {
        match self
            .run_structured_core::<T>(user_input, session_id, tool_confirmations)
            .await
        {
            Ok(result) => {
                self.session_manager
                    .save(result.context.session.clone())
                    .await?;
                Ok(result)
            }
            Err(err) => Err(err),
        }
    }

    /// 把 ExecutionContext 里的完整历史，翻译成这一轮要发给模型的消息列表<br/>
    /// 以后要做上下文裁剪 / 摘要，只需要改这一个函数，不用动别的地方
    fn build_messages(
        &self,
        request: &LlmRequest,
    ) -> anyhow::Result<Vec<ChatCompletionRequestMessage>> {
        let mut messages = Vec::new();

        if let Some(system) = self.instructions.as_ref() {
            messages.push(
                ChatCompletionRequestSystemMessageArgs::default()
                    .content(system.as_str())
                    .build()?
                    .into(),
            );
        }

        for extra_instruction in &request.instructions {
            messages.push(
                ChatCompletionRequestSystemMessageArgs::default()
                    .content(extra_instruction.as_str())
                    .build()?
                    .into(),
            );
        }

        for content in &request.contents {
            match content {
                ContentItem::Message { role, content } => {
                    let message = if role == "user" {
                        ChatCompletionRequestUserMessageArgs::default()
                            .content(content.as_str())
                            .build()?
                            .into()
                    } else {
                        ChatCompletionRequestAssistantMessageArgs::default()
                            .content(content.as_str())
                            .build()?
                            .into()
                    };

                    messages.push(message);
                }
                ContentItem::ToolCall(ToolCall {
                    tool_call_id,
                    name,
                    arguments,
                }) => {
                    let tool_call =
                        ChatCompletionMessageToolCalls::Function(ChatCompletionMessageToolCall {
                            id: tool_call_id.clone(),
                            function: FunctionCall {
                                name: name.clone(),
                                arguments: arguments.to_string(),
                            },
                        });

                    // 同一轮可能请求多个工具调用
                    // 这些 ToolCall 要合并进同一条 assistant 消息里
                    // 否则 API 会认为这是好几条不同的助手消息
                    if let Some(ChatCompletionRequestMessage::Assistant(last)) = messages.last_mut()
                    {
                        last.tool_calls.get_or_insert_with(Vec::new).push(tool_call);
                    } else {
                        messages.push(
                            ChatCompletionRequestAssistantMessageArgs::default()
                                .tool_calls(vec![tool_call])
                                .build()?
                                .into(),
                        );
                    }
                }
                ContentItem::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } => {
                    let message = ChatCompletionRequestToolMessageArgs::default()
                        .tool_call_id(tool_call_id.as_str())
                        .content(content.as_str())
                        .build()?
                        .into();
                    messages.push(message);
                }
            }
        }

        Ok(messages)
    }

    async fn prepare_llm_request(
        &self,
        context: &mut ExecutionContext,
    ) -> anyhow::Result<LlmRequest> {
        if let (Some(raw_pendings), Some(raw_confirmations)) = (
            context.state_mut().remove("pending_tool_calls"),
            context.state_mut().remove("tool_confirmations"),
        ) {
            let confirmation_results = self
                .process_confirmations(context, raw_pendings, raw_confirmations)
                .await?;
            if !confirmation_results.is_empty() {
                context.add_event(Event::new(
                    context.execution_id.clone(),
                    "tool",
                    confirmation_results,
                ));
            }
        }

        let contents = context
            .events()
            .iter()
            .flat_map(|event| &event.content)
            .cloned()
            .collect();

        let mut request = LlmRequest {
            instructions: Vec::new(),
            contents,
        };

        for callback in &self.before_llm_callbacks {
            callback.call(context, &mut request).await;
        }

        Ok(request)
    }

    /// 执行批准工具<br/>
    /// 并把执行结果加入上下文
    async fn process_confirmations(
        &self,
        context: &mut ExecutionContext,
        raw_pendings: Value,
        raw_confirmations: Value,
    ) -> anyhow::Result<Vec<ContentItem>> {
        let pending_calls = serde_json::from_value::<Vec<PendingToolCall>>(raw_pendings)?;
        let confirmations = serde_json::from_value::<Vec<ToolConfirmation>>(raw_confirmations)?;

        let confirmation_map = confirmations
            .into_iter()
            .map(|confirmation| (confirmation.tool_call_id.clone(), confirmation))
            .collect::<HashMap<_, _>>();

        let mut results = Vec::with_capacity(pending_calls.len());

        for call in pending_calls {
            let PendingToolCall {
                confirmation_message: _,
                tool_call:
                    ToolCall {
                        tool_call_id,
                        name,
                        arguments,
                    },
            } = call;

            let confirmation = confirmation_map.get(&tool_call_id);

            let (status, content) = match confirmation {
                Some(confirmation) if confirmation.approved => {
                    let mut arguments = arguments.as_object().cloned().unwrap_or_default();
                    if let Some(overrides) = &confirmation.modified_arguments {
                        arguments.extend(overrides.clone());
                    }
                    let args_json = Value::Object(arguments).to_string();
                    match self.toolbox.get(&name) {
                        Some(tool) => match tool.execute(&args_json, context).await {
                            Ok(result) => (ToolResultStatus::Success, result),
                            Err(err) => (
                                ToolResultStatus::Error,
                                format!("Tool execution error: {}", err),
                            ),
                        },
                        None => (
                            ToolResultStatus::Error,
                            format!("Tool execution error: unknown tool {}", name),
                        ),
                    }
                }
                Some(confirmation) => {
                    let reason = confirmation
                        .reason
                        .clone()
                        .unwrap_or_else(|| "Tool execuiton was rejected by user.".into());
                    (ToolResultStatus::Error, reason)
                }
                None => (
                    ToolResultStatus::Error,
                    "Tool execuiton was not approved.".into(),
                ),
            };

            results.push(ContentItem::ToolResult {
                tool_call_id,
                name,
                status,
                content,
            });
        }

        Ok(results)
    }

    /// 把模型这一轮请求调用的工具，记成一个 "agent" 作者的 Event
    fn record_tool_calls(
        &self,
        context: &mut ExecutionContext,
        tool_calls: &[ChatCompletionMessageToolCalls],
    ) {
        let mut call_items = Vec::new();

        for tool_call in tool_calls {
            let ChatCompletionMessageToolCalls::Function(ChatCompletionMessageToolCall {
                id: tool_call_id,
                function:
                    FunctionCall {
                        name: function_name,
                        arguments,
                    },
            }) = tool_call
            else {
                continue;
            };

            let arguments = serde_json::from_str::<Value>(arguments).unwrap_or(Value::Null);

            call_items.push(ContentItem::ToolCall(ToolCall {
                tool_call_id: tool_call_id.clone(),
                name: function_name.clone(),
                arguments,
            }));
        }
        context.add_event(Event::new(
            context.execution_id.as_str(),
            "agent",
            call_items,
        ));
    }

    /// 真正去执行这一轮的每一个工具调用，把结果记成一个 "tool" 作者的 Event<br/>
    /// 这里把 ExecutionContext 传给每个工具，有些工具需要读取 context ，有些不需要<br/>
    /// 但是接口已经留好了
    async fn execute_tool_calls(
        &self,
        context: &mut ExecutionContext,
        tool_calls: &[ChatCompletionMessageToolCalls],
    ) {
        let mut result_items = Vec::new();
        let mut pending_tool_calls = Vec::new();

        for tool_call in tool_calls {
            let ChatCompletionMessageToolCalls::Function(ChatCompletionMessageToolCall {
                id: tool_call_id,
                function:
                    FunctionCall {
                        name: function_name,
                        arguments,
                    },
            }) = tool_call
            else {
                continue;
            };

            tracing::info!("Tool call: {} {}", function_name, arguments);

            let arguments_value = serde_json::from_str::<Value>(arguments).unwrap_or(Value::Null);

            if let Some(tool) = self.toolbox.get(function_name)
                && tool.requires_confirmation()
            {
                tracing::info!("Tool call requires confirmation: {}", function_name);

                pending_tool_calls.push(PendingToolCall {
                    confirmation_message: tool.get_confirmation_message(&arguments_value),
                    tool_call: ToolCall {
                        tool_call_id: tool_call_id.clone(),
                        name: function_name.clone(),
                        arguments: arguments_value,
                    },
                });

                continue;
            }

            let tool_call_view = ToolCallView {
                tool_call_id: &tool_call_id,
                name: &function_name,
                arguments: &arguments_value,
            };

            let mut short_circuited = None;
            for callback in &self.before_tool_callbacks {
                if let Some(result) = callback.call(&context, tool_call_view).await {
                    short_circuited = Some(result);
                    break;
                }
            }

            let (mut status, mut content) = match short_circuited {
                Some(result) => (ToolResultStatus::Success, result),
                None => match self.toolbox.get(function_name) {
                    Some(tool) => match tool.execute(arguments, &context).await {
                        Ok(result) => {
                            tracing::info!("Tool result: {}", result);
                            (ToolResultStatus::Success, result)
                        }
                        Err(err) => {
                            let msg = format!("Tool execution error: {}", err);
                            tracing::error!(msg);
                            (ToolResultStatus::Error, msg)
                        }
                    },
                    None => {
                        let msg = format!("Tool execution error: unknown tool {}", function_name);
                        tracing::error!(msg);
                        (ToolResultStatus::Error, msg)
                    }
                },
            };

            for callback in &self.after_tool_callbacks {
                let tool_result = ToolResultView {
                    tool_call_id: &tool_call_id,
                    name: &function_name,
                    status,
                    content: &content,
                };
                if let Some(result) = callback.call(&context, tool_result).await {
                    (status, content) = result;
                    break;
                }
            }

            result_items.push(ContentItem::ToolResult {
                tool_call_id: tool_call_id.clone(),
                name: function_name.clone(),
                status,
                content,
            });
        }

        if !pending_tool_calls.is_empty() {
            let value = serde_json::to_value(pending_tool_calls).unwrap_or(Value::Null);
            context
                .state_mut()
                .insert("pending_tool_calls".into(), value);
        }

        context.add_event(Event::new(
            context.execution_id.as_str(),
            "tool",
            result_items,
        ));
    }
}

fn final_answer_tool_definition<T>() -> anyhow::Result<ChatCompletionTools>
where
    T: JsonSchema,
{
    let schema = schemars::schema_for!(T);
    let schema_json = serde_json::to_value(schema)?;

    let function = FunctionObjectArgs::default()
        .name("final_answer")
        .description("Return the fianl structured answer matching the required schema.")
        .parameters(schema_json)
        .build()
        .map_err(|err| anyhow::anyhow!("Failed to build final_answer tool definition: {}", err))?;

    Ok(ChatCompletionTools::Function(ChatCompletionTool {
        function,
    }))
}
