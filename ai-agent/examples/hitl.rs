//! Human In The Loop
use ai_agent::{
    agent::{
        Agent, AgentResult, AgentStatus, ContentItem, ExecutionContext, PendingToolCall,
        ToolConfirmation, context::TokenUsage, event::ToolCall,
    },
    callback::{
        approval::ApprovalCallback, context_optimizer::ContextOptimizer,
        search_compressor::SearchCompressorCallback,
    },
    llm_router::constant::DEEPSEEK_FLASH,
    tools::{build_file_explorer_toolbox, build_toolbox},
};
use chrono::Local;
use std::{
    io::{self, Write},
    sync::Arc,
};
use tracing::Level;
use uuid::Uuid;

const HELP: &str = "命令：
    /help       显示帮助
    /new        开启一个新对话
    /session    显示当前会话 ID
    /quit       退出

直接输入问题即可。助手可以收缩网页、计算费用、管理费用、探索文件，
并在执行删除文件前请求确认。";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;
    tracing_subscriber::fmt().with_max_level(Level::INFO).init();

    println!("Rust AI Agent");
    println!("输入 /help 查看命令，输入 /quit 退出。");
    println!("正在连接工具……");

    let mut toolbox = build_toolbox().await?;
    toolbox.extend(build_file_explorer_toolbox(DEEPSEEK_FLASH));
    let toolbox = Arc::new(toolbox);

    let now = Local::now().format("%Y-%m-%d %H:%M:%S");
    let instructions = format!(
        "你是一位可靠、简洁、会主动使用工具的终端 AI 助手。

当前本地时间：{}
请将“今天、昨天、明天、本周、本月”等相对时间解释为相对于这个时间。

工具原则：
1. 可以直接回答的问题直接回答；需要最新信息时使用 web_search。
2. 需要精确计算时使用 calculator ，不要心算猜测。
3. 涉及费用数据时使用 Expense MCP 工具，不要编造记录。
4. 探索压缩包或文件时，先 unzip_file / list_files / read_file / analyze_image 获取事实再下结论。
5. 删除文件是不可逆操作，只有用户明确要求且确认后才执行。
6. 工具返回后直接给出自然、准确的结论，不要泄露内部推理。",
        now
    );

    let agent = Agent::new(DEEPSEEK_FLASH, Some(instructions), toolbox)
        .with_max_steps(12)
        .with_before_tool_callback(Arc::new(ApprovalCallback::new(["delete_file"])))
        .with_after_tool_callback(Arc::new(SearchCompressorCallback))
        .with_before_llm_callback(Arc::new(ContextOptimizer {
            token_threshold: 20_000,
            compation_keep_recent: 6,
            summarization_keep_recent: 6,
            ..ContextOptimizer::new(DEEPSEEK_FLASH)
        }));

    let mut session_id = new_session_id();
    let mut session_usage = TokenUsage::default();

    loop {
        print!("You [{}]> ", short_session_id(&session_id));
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;

        let input = input.trim();
        if input.is_empty() {
            continue;
        }

        match input {
            "/help" => println!("{}", HELP),
            "/quit" => {
                println!("再见！");
                break;
            }
            "/new" => {
                session_id = new_session_id();
                session_usage = TokenUsage::default();
            }
            "/session" => println!("当前会话：{}", session_id),
            command if command.starts_with("/") => {
                println!("未知命令：{}（输入 /help 查看帮助）", command)
            }
            prompt => {
                println!("助手正在处理……");
                match run_turn(&agent, prompt, &session_id, &mut session_usage).await {
                    Ok(result) => print_result(&result, session_usage),
                    Err(err) => {
                        eprintln!("执行失败：{}", err);
                        eprintln!("你可以继续输入问题，或使用 /new 开始新对话。");
                    }
                }
            }
        }
    }

    Ok(())
}

fn new_session_id() -> String {
    Uuid::new_v4().to_string()
}

fn short_session_id(id: &str) -> &str {
    id.get(..8).unwrap_or(id)
}

async fn run_turn(
    agent: &Agent,
    prompt: &str,
    session_id: &str,
    session_usage: &mut TokenUsage,
) -> anyhow::Result<AgentResult> {
    let mut result = agent.run(Some(prompt), session_id, None).await?;
    *session_usage += result.context.usage;
    print_tool_trace(&result.context);

    if result.status == AgentStatus::PendingConfirmation {
        let confirmations = ask_for_confirmations(&result.pending_tool_calls)?;
        result = agent.run(None, session_id, Some(confirmations)).await?;
        *session_usage += result.context.usage;
        print_tool_trace(&result.context);
    }

    Ok(result)
}

fn print_tool_trace(context: &ExecutionContext) {
    let items = context
        .events()
        .iter()
        .filter(|event| event.execution_id == context.execution_id)
        .flat_map(|event| event.content.iter());

    for item in items {
        match item {
            ContentItem::ToolCall(ToolCall {
                name, arguments, ..
            }) => {
                println!("调用工具：{}", name);
                println!("工具参数：{}", arguments);
            }
            ContentItem::ToolResult {
                name,
                status,
                content,
                ..
            } => {
                let char_count = content.chars().count();
                let preview: String = content.chars().take(500).collect();
                let suffix = if char_count > 500 { "..." } else { "" };
                println!("工具结果：{} [{:?}]", name, status);
                println!("{}{}", preview, suffix);
            }
            ContentItem::Message { .. } => {}
        }
    }
}

fn ask_for_confirmations(
    pending_calls: &[PendingToolCall],
) -> anyhow::Result<Vec<ToolConfirmation>> {
    let mut confirmations = Vec::with_capacity(pending_calls.len());

    for PendingToolCall {
        confirmation_message,
        tool_call:
            ToolCall {
                tool_call_id,
                name,
                arguments,
            },
    } in pending_calls
    {
        println!("需要确认");
        println!("调用工具：{}", name);
        println!("工具参数：{}", arguments);
        println!("{}", confirmation_message);
        print!("确认执行？（y/n）：");
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;

        let approved = input.trim().eq_ignore_ascii_case("y");
        let confirmation = ToolConfirmation {
            tool_call_id: tool_call_id.clone(),
            reason: (!approved).then(|| "用户拒绝了这次操作".into()),
            approved,
            modified_arguments: None,
        };

        confirmations.push(confirmation);
    }

    Ok(confirmations)
}

fn print_result(result: &AgentResult, session_usage: TokenUsage) {
    let TokenUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens,
    } = session_usage;

    println!(
        "助手：{}",
        result
            .output
            .as_ref()
            .map(String::as_str)
            .unwrap_or("这次操作没有生成最终回答。")
    );
    println!(
        "（本次 {} 步，本次 {} tokens；会话累计 prompt={} completion={} total={} tokens）",
        result.context.current_step,
        result.context.usage.total_tokens,
        prompt_tokens,
        completion_tokens,
        total_tokens,
    );
}
