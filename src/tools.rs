use crate::tools::{
    calculator::implement::CalculatorTool,
    mcp::{client::McpClient, tool::McpTool},
    tool::Tool,
    web_search::implement::WebSearchTool,
};
use std::{collections::HashMap, sync::Arc};

pub type ToolBox = HashMap<String, Box<dyn Tool>>;

pub async fn build_toolbox() -> anyhow::Result<ToolBox> {
    let mut tools: Vec<Box<dyn Tool>> = vec![Box::new(CalculatorTool), Box::new(WebSearchTool)];

    let mcp_client = Arc::new(McpClient::connect().await?);

    let iter = mcp_client
        .list_tools()
        .await?
        .into_iter()
        .map(|tool| Box::new(McpTool::new(Arc::clone(&mcp_client), tool)) as _);

    tools.extend(iter);

    Ok(tools
        .into_iter()
        .map(|tool| (tool.name().into(), tool))
        .collect())
}

pub mod calculator;
pub mod mcp;
pub mod tool;
pub mod web_search;
